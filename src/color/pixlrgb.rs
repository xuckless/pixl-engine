//! PixlRGB, PIXL's working space (Pass 78, 2026-10-03).
//!
//! Every float pass works in linear PixlRGB: the master, a grade's
//! `LinearWorking` stage, a RAW's Scene frame, `analyze`'s `Linear` domain,
//! the lens and the retouch. Its primaries are the smallest triangle in CIE
//! 1976 u′v′ that holds the whole visible range — the convex hull of the
//! CIE 1931 2° observer's spectral locus, 360–830 nm, since every mixture of
//! spectral lights lies on a chord between two of them — rounded outward to
//! four decimals, with D65 white. `colorfit pixlrgb` finds it
//! (`tools/colorfit/src/pixlrgb.rs` writes out how), and it was chosen
//! on the chart page from the five candidates there.
//!
//! The visible range is drawn together with the primaries of the four
//! standard spaces PIXL names (sRGB, Display P3, Adobe RGB, Rec.2020) as
//! published: P3's and Rec.2020's red have `x + y = 1` (`Z = 0`, which no
//! light has), so they lie just past the locus (by 1.15e-4 and 3.9e-5 in
//! xy), and the triangle chosen holds them too (option B).
//!
//! So every colour a camera records under daylight, and every colour of a
//! standard space, is positive in it, and 6.2% of the triangle in u′v′
//! (27.2% in xy) is not a colour at all. A per-channel edit can push a pixel
//! there; the master's guard answers that.
//! Two of its primaries lie outside the diagram (green's x and blue's y are
//! negative), and blue's luminance weight is negative: a real colour's
//! luminance is never below zero, a non-colour's can be.
//!
//! Its integer form, the profile other software reads, is the same
//! primaries under a pure 2.2 power curve, SDR, 0 to white; HDR in PixlRGB is
//! linear float only. No CICP code names it, so a frame in
//! linear PixlRGB carries PIXL's own ICC profile ([`cms::pixlrgb_icc`]),
//! which `cms` recognises byte for byte and enters exactly.
//!
//! [`cms::pixlrgb_icc`]: crate::color::cms::pixlrgb_icc

use crate::color::hdr::{self, Mat3};

/// The primaries, CIE 1931 xy: red, green, blue. **The one place they are
/// named**; the master, `cms`'s working profile and every move in and out
/// read them here. Public so that a reader of a report (`RawReport::
/// camera_to_working`, a Scene frame's floats) can state what it is in.
pub const PRIMARIES_XY: [[f64; 2]; 3] = [[0.7360, 0.2644], [-0.3256, 1.3204], [0.1414, -0.0105]];

/// The working space, named for reports.
pub const LINEAR_NAME: &str = "linear PixlRGB";

/// The integer form's curve: a pure power, `V = L^(1/2.2)`, 0 to white,
/// with 2.2 as an ICC profile holds it (s15.16: 144179/65536 =
/// 2.19999695), as `cms`'s Adobe RGB gamma is 563/256. A profile read from
/// the published file then evaluates as the one PIXL builds, bit for bit.
pub(crate) const INTEGER_GAMMA: f64 = 144_179.0 / 65_536.0;

/// The profiles' copyright tag: PIXL's terms (CC BY-SA 4.0, chosen
/// knowingly over a no-conditions profile, round 9), crediting the CIE whose
/// observer the primaries are derived from.
pub(crate) const COPYRIGHT: &str = "Copyright (c) 2026 Syed Ali (xuckless), PixlFoundation. \
     Licensed under CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/). \
     Primaries derived from the CIE 1931 standard colorimetric observer, \
     CIE 2019, DOI 10.25039/CIE.DS.xvudnb9b.";

/// Linear PixlRGB → CIE XYZ, D65 white at `Y = 1`.
pub(crate) fn rgb_to_xyz() -> Mat3 {
    hdr::rgb_to_xyz(PRIMARIES_XY)
}

/// The luminance weights: the `Y` row of [`rgb_to_xyz`]. Blue's is
/// negative (about −0.0131).
pub(crate) fn luma() -> [f32; 3] {
    let m = rgb_to_xyz();
    [m[1][0] as f32, m[1][1] as f32, m[1][2] as f32]
}

/// The matrix from linear light in primaries `p` (D65) to linear PixlRGB:
/// `working = M · source`.
pub(crate) fn from_primaries(p: [[f64; 2]; 3]) -> Mat3 {
    hdr::mul(&hdr::invert(&rgb_to_xyz()), &hdr::rgb_to_xyz(p))
}

/// The matrix from linear PixlRGB to linear light in primaries `p` (D65).
pub(crate) fn into_primaries(p: [[f64; 2]; 3]) -> Mat3 {
    hdr::mul(&hdr::invert(&hdr::rgb_to_xyz(p)), &rgb_to_xyz())
}

/// Rec.2020's primaries (CICP 9): what every PQ/HLG signal is in, and so
/// what the working space is moved into before one is encoded and out of
/// after one is decoded.
pub(crate) const REC2020_XY: [[f64; 2]; 3] = [[0.708, 0.292], [0.170, 0.797], [0.131, 0.046]];

/// Linear PixlRGB → linear Rec.2020.
pub(crate) fn to_rec2020() -> Mat3 {
    into_primaries(REC2020_XY)
}

/// Linear Rec.2020 → linear PixlRGB.
pub(crate) fn from_rec2020() -> Mat3 {
    from_primaries(REC2020_XY)
}

/// `m` over every three-channel pixel of `buf`, in place; a one-channel
/// buffer has no primaries and is left alone.
pub(crate) fn apply(buf: &mut [f32], channels: usize, m: &Mat3) {
    if channels == 3 {
        hdr::apply_matrix(buf, m);
    }
}

// ── The guard ───────────────────────────────────────────────────────────────

/// D65, CIE 1931 xy: the working space's white.
const D65_XY: [f64; 2] = [0.3127, 0.3290];

/// How far outside [`VISIBLE_RANGE_XY`] (a distance in xy) a chromaticity
/// still counts as a colour: 1e-5. A real colour computed in `f32` through a
/// camera's matrix lands up to about 1.3e-7 off its chromaticity, so every
/// real colour keeps its bits with a margin of more than seventy; a
/// just-noticeable step is about 1e-3, so nothing left this close outside
/// can be seen.
pub const GUARD_TOLERANCE_XY: f64 = 1e-5;

/// The guard (Pass 78): in the master, a colour a grade step pushes out of
/// the visible range is pulled back onto its edge, keeping its luminance
/// and its dominant wavelength. It runs after every grade stage and every
/// layer's composite, on three channels (grey has no chromaticity to
/// leave).
///
/// For a pixel `v` (linear PixlRGB), `(X, Y, Z) = M v`, `S = X + Y + Z`:
///
/// ```text
/// colour(v)  ⇔  v = 0, or Y > 0, S > 0 and (x, y) = (X, Y)/S lies within
///               GUARD_TOLERANCE_XY of VISIBLE_RANGE_XY (a signed distance
///               to every edge ≥ −GUARD_TOLERANCE_XY)
/// ```
///
/// A pixel that was a colour before the step and is not one after it was
/// pushed out, and only it moves; every other pixel keeps its bits:
///
/// ```text
/// Y ≤ 0:  v' = 0                       no light left: black
/// Y > 0:  p = (X/Y, Z/Y), w = D65's (X/Y, Z/Y)
///         k = the k in (0, 1] where w + k (p − w) meets the range's edge
///             (the range in these coordinates: each vertex (x/y, (1−x−y)/y))
///         v' = M⁻¹ · Y (w_a + k (p_a − w_a), 1, w_c + k (p_c − w_c))
/// ```
///
/// A pulled value `f32` cannot hold (the subnormal band, every channel
/// below about 2.2e-38, where rounding puts it back where it was) is black
/// too: there is no light there to keep, and the guard's output is always a
/// colour (proofs/pixlrgb, the guard's fuzz).
///
/// `(X/Y, Z/Y)` is a central projection of `(x, y)`, so the line from
/// white through `p` is the line from white through `(x, y)`: the pull
/// keeps the dominant wavelength (or, past the purple line, the
/// complementary one) and `Y`, and it is defined where `S ≤ 0` too, where a
/// pushed value has no chromaticity at all. A pixel that was not a colour
/// before the step (a camera's noise below black, a surface lit by a light
/// the camera's calibration cannot place) is left as it is: the guard
/// answers what a step does, never what the source holds.
pub struct Guard {
    to_xyz: Mat3,
    /// Linear PixlRGB → linear Rec.2020, for the quick accept.
    to_rec2020: Mat3,
    from_xyz: Mat3,
    /// Every edge of the range in xy: its start, its end and its length.
    edges: Vec<([f64; 2], [f64; 2], f64)>,
    /// A polygon of every eighth vertex: inside the range, so a point
    /// inside it is a colour without the other edges looked at.
    inner: Vec<([f64; 2], [f64; 2])>,
    /// The range's vertices in `(X/Y, Z/Y)`, and white there.
    range_ac: Vec<[f64; 2]>,
    white_ac: [f64; 2],
}

/// [`Guard::device_tables`]: what the device's guard reads (Pass 116d).
pub(crate) struct DeviceTables {
    pub to_xyz: Mat3,
    pub to_rec2020: Mat3,
    pub from_xyz: Mat3,
    /// The inner polygon's edges as lines `(e_x, e_y, c)`.
    pub inner: Vec<[f64; 3]>,
    /// The range's edges as lines, the tolerance in `c`.
    pub edges: Vec<[f64; 3]>,
    /// The range's vertices in `(X/Y, Z/Y)`, for the pull.
    pub range_ac: Vec<[f64; 2]>,
    pub white_ac: [f64; 2],
}

/// `(b − a) × (p − a)`: positive when `p` lies left of `a → b`.
fn cross(a: [f64; 2], b: [f64; 2], p: [f64; 2]) -> f64 {
    (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])
}

impl Default for Guard {
    fn default() -> Self {
        Self::new()
    }
}

impl Guard {
    pub fn new() -> Self {
        let r = &VISIBLE_RANGE_XY;
        let n = r.len();
        let edges = (0..n)
            .map(|i| {
                let (a, b) = (r[i], r[(i + 1) % n]);
                (a, b, (b[0] - a[0]).hypot(b[1] - a[1]))
            })
            .collect();
        let corners: Vec<[f64; 2]> = r.iter().step_by(8).copied().collect();
        let inner = (0..corners.len())
            .map(|i| (corners[i], corners[(i + 1) % corners.len()]))
            .collect();
        let ac = |[x, y]: [f64; 2]| [x / y, (1.0 - x - y) / y];
        Guard {
            to_xyz: rgb_to_xyz(),
            to_rec2020: to_rec2020(),
            from_xyz: hdr::invert(&rgb_to_xyz()),
            edges,
            inner,
            range_ac: r.iter().map(|&p| ac(p)).collect(),
            white_ac: ac(D65_XY),
        }
    }

    fn xyz(&self, v: &[f32]) -> [f64; 3] {
        let m = &self.to_xyz;
        [0, 1, 2].map(|r| (0..3).map(|c| m[r][c] * f64::from(v[c])).sum())
    }

    /// Whether `v` (three channels, linear PixlRGB) is a colour (above).
    /// Public so that a measurement can ask what the guard would leave.
    pub fn colour(&self, v: &[f32]) -> bool {
        v.iter().all(|&c| c == 0.0) || self.in_rec2020(v) || self.in_range(v)
    }

    /// Inside Rec.2020's triangle, which the range holds (its primaries are
    /// among the range's vertices): every channel of `v` in Rec.2020 at or
    /// above 0, not all 0. Such a pixel is a colour without the range looked
    /// at, and nearly every pixel of a photograph is one. The move's
    /// rounding (about 1e-15) is far inside `GUARD_TOLERANCE_XY`, so this
    /// never calls a pixel a colour that [`Guard::in_range`] would not.
    fn in_rec2020(&self, v: &[f32]) -> bool {
        let m = &self.to_rec2020;
        (0..3).all(|r| (0..3).map(|c| m[r][c] * f64::from(v[c])).sum::<f64>() >= 0.0)
    }

    /// The definition above, for a pixel that is not black.
    fn in_range(&self, v: &[f32]) -> bool {
        let [x, y, z] = self.xyz(v);
        let s = x + y + z;
        if y <= 0.0 || s <= 0.0 {
            return false;
        }
        let p = [x / s, y / s];
        if self.inner.iter().all(|&(a, b)| cross(a, b, p) >= 0.0) {
            return true;
        }
        self.edges
            .iter()
            .all(|&(a, b, len)| cross(a, b, p) / len >= -GUARD_TOLERANCE_XY)
    }

    /// `v` pulled back onto the range's edge (above).
    fn pull(&self, v: &mut [f32]) {
        let [x, y, z] = self.xyz(v);
        if y <= 0.0 {
            v[..3].fill(0.0);
            return;
        }
        let (w, p) = (self.white_ac, [x / y, z / y]);
        let d = [p[0] - w[0], p[1] - w[1]];
        let n = self.range_ac.len();
        // The exit is the least positive `along` over every edge line, with
        // no test of where on its segment it lands: the range is convex in
        // these coordinates and white strictly inside it, so the inside of the
        // ray is exactly [0, that] (proofs/pixlrgb, Guard.lean: `inside_iff`,
        // `exit_is_boundary`, `cross_ac`). The device does the same; a segment
        // test only adds a rounding edge at a vertex.
        let mut k = 1.0f64;
        for i in 0..n {
            let (a, b) = (self.range_ac[i], self.range_ac[(i + 1) % n]);
            let e = [b[0] - a[0], b[1] - a[1]];
            let denom = d[0] * e[1] - d[1] * e[0];
            if denom == 0.0 {
                continue;
            }
            let aw = [a[0] - w[0], a[1] - w[1]];
            let along = (aw[0] * e[1] - aw[1] * e[0]) / denom;
            if along > 0.0 {
                k = k.min(along);
            }
        }
        let xyz = [y * (w[0] + k * d[0]), y, y * (w[1] + k * d[1])];
        let m = &self.from_xyz;
        for (r, out) in v.iter_mut().take(3).enumerate() {
            *out = (0..3).map(|c| m[r][c] * xyz[c]).sum::<f64>() as f32;
        }
        if !self.colour(v) {
            v[..3].fill(0.0);
        }
    }

    /// The guard's tables as the device reads them (Pass 116d), in f64 for
    /// the caller to split. Each edge as a line `(e_x, e_y, c)` with
    /// `e = b − a`: `(x, y)` lies on its inner side within the tolerance
    /// when `e_x·Y − e_y·X − c·S ≥ 0` (`S > 0`), which is [`Guard::colour`]'s
    /// `cross(a, b, p) / len ≥ −GUARD_TOLERANCE_XY` multiplied out by `S`
    /// and `len` (so the device divides nothing); the inner polygon's lines
    /// carry no tolerance (`cross ≥ 0`).
    pub(crate) fn device_tables(&self) -> DeviceTables {
        let line = |a: [f64; 2], b: [f64; 2], slack: f64| {
            let e = [b[0] - a[0], b[1] - a[1]];
            [e[0], e[1], e[0] * a[1] - e[1] * a[0] - slack]
        };
        DeviceTables {
            to_xyz: self.to_xyz,
            to_rec2020: self.to_rec2020,
            from_xyz: self.from_xyz,
            inner: self.inner.iter().map(|&(a, b)| line(a, b, 0.0)).collect(),
            edges: self
                .edges
                .iter()
                .map(|&(a, b, len)| line(a, b, GUARD_TOLERANCE_XY * len))
                .collect(),
            range_ac: self.range_ac.clone(),
            white_ac: self.white_ac,
        }
    }

    /// Which of `buf`'s pixels (three channels each) are colours: one bit a
    /// pixel, 64 to a word, pixel `i` at bit `i % 64` of word `i / 64`.
    pub(crate) fn colours(&self, buf: &[f32], threads: usize) -> Vec<u64> {
        let pixels = buf.len() / 3;
        let words = crate::par::map_ranges(pixels.div_ceil(64), threads, |first, count| {
            (first..first + count)
                .map(|word| {
                    let end = ((word + 1) * 64).min(pixels);
                    (word * 64..end).fold(0u64, |bits, i| {
                        bits | (u64::from(self.colour(&buf[i * 3..i * 3 + 3])) << (i % 64))
                    })
                })
                .collect::<Vec<u64>>()
        });
        words.concat()
    }

    /// After a step: every pixel `before` marks as a colour that is not one
    /// now is pulled back. Returns the colours now (the pulled pixels among
    /// them) and how many were pulled.
    pub(crate) fn after(&self, buf: &mut [f32], before: &[u64], threads: usize) -> (Vec<u64>, u64) {
        let runs = crate::par::map_runs(buf, 3 * 64, threads, |first, run| {
            let mut pulled = 0u64;
            let words: Vec<u64> = run
                .chunks_mut(3 * 64)
                .enumerate()
                .map(|(j, block)| {
                    let was = before[first + j];
                    let mut now = 0u64;
                    for (bit, px) in block.as_chunks_mut::<3>().0.iter_mut().enumerate() {
                        let colour = self.colour(px);
                        if !colour && was >> bit & 1 == 1 {
                            // As `clip` (Pass 98 C19): not a number has no
                            // light to keep.
                            if px.iter().all(|c| c.is_finite()) {
                                self.pull(px);
                            } else {
                                px.fill(0.0);
                            }
                            pulled += 1;
                        }
                        now |= u64::from(colour || was >> bit & 1 == 1) << bit;
                    }
                    now
                })
                .collect();
            (words, pulled)
        });
        let pulled = runs.iter().map(|r| r.1).sum();
        (runs.into_iter().flat_map(|r| r.0).collect(), pulled)
    }

    /// The final guard (Pass 80): every pixel of `buf` (three channels each)
    /// that is not a colour, whatever made it so, pulled onto the range's
    /// edge by the same rule as a step's pull (`Y ≤ 0` to black). A colour
    /// keeps its bits. Returns how many were pulled.
    pub(crate) fn clip(&self, buf: &mut [f32], threads: usize) -> u64 {
        crate::par::map_runs(buf, 3, threads, |_, run| {
            let mut pulled = 0u64;
            for px in run.as_chunks_mut::<3>().0 {
                if !self.colour(px) {
                    // Not a number has no light to keep.
                    if px.iter().all(|c| c.is_finite()) {
                        self.pull(px);
                    } else {
                        px.fill(0.0);
                    }
                    pulled += 1;
                }
            }
            pulled
        })
        .into_iter()
        .sum()
    }
}
/// What the guard counts as a colour: the convex hull, counter-clockwise, in
/// CIE 1931 xy, of every row of the CIE 1931 2° table (360–830 nm at 1 nm)
/// and the primaries of sRGB, Display P3, Adobe RGB and Rec.2020 as
/// published (P3's and Rec.2020's red, with `x + y = 1`, lie just past the
/// locus). `colorfit pixlrgb` writes it (`guard_range`), and
/// `tests/colour_accuracy.rs` holds this copy to it bit for bit.
pub const VISIBLE_RANGE_XY: [[f64; 2]; 152] = [
    [0.003636384225452768, 0.6330113827508044],
    [0.00398242535235287, 0.6104474976386743],
    [0.004875429992690795, 0.5871164380446025],
    [0.006284851572640022, 0.5630684563216156],
    [0.008168028004667443, 0.5384230705117519],
    [0.010475700683125562, 0.513404245160212],
    [0.013183041153080763, 0.4882070684122802],
    [0.016268471267238335, 0.46295450798860593],
    [0.019704636302953663, 0.4377558886520738],
    [0.023459942547079473, 0.41270347909352056],
    [0.027494190534784295, 0.38792132828082937],
    [0.03175647037892084, 0.36359769324634267],
    [0.03619510915393985, 0.33989993441394173],
    [0.040757315336025356, 0.31698108083999443],
    [0.04539073467477772, 0.2949759646062875],
    [0.05003149705811967, 0.27400180321980216],
    [0.054666522876195216, 0.25409559074702476],
    [0.05931582798062307, 0.23525374024124548],
    [0.06399302368690665, 0.21746760540506083],
    [0.06870592129105553, 0.20072321772810223],
    [0.07343725990474977, 0.18503188052711952],
    [0.07811598573330121, 0.17042048647650457],
    [0.08267953448197098, 0.15686595807723955],
    [0.08708243172709643, 0.14431658268023254],
    [0.09129350700227118, 0.13270204248699016],
    [0.09530405621499127, 0.12194486325465793],
    [0.0991275999016733, 0.11200703303719517],
    [0.10277586294650982, 0.1028637388181517],
    [0.10626073531792782, 0.0944860722037205],
    [0.10959432361561004, 0.08684251118309423],
    [0.11277605484761011, 0.07989582289596087],
    [0.11580735876839725, 0.07358070797284144],
    [0.11870127645203925, 0.06783044353234861],
    [0.12146858391308266, 0.06258767206655327],
    [0.12411847672778563, 0.05780251337374046],
    [0.12666215697700947, 0.05342591977304972],
    [0.131, 0.046],
    [0.13550267119961146, 0.039879121472127785],
    [0.13736375793511826, 0.03740309044363408],
    [0.13912068242657052, 0.035200572826801745],
    [0.1407956466645903, 0.03321315460626004],
    [0.14240509019010106, 0.031393583986229545],
    [0.14396039603960395, 0.0297029702970297],
    [0.14546837177852154, 0.028118433329704512],
    [0.1469282265013757, 0.0266351858576878],
    [0.1483368170679487, 0.025247398431728255],
    [0.14969056475871326, 0.023950330195758446],
    [0.15098540837597121, 0.022740193291642983],
    [0.1522192362282525, 0.02161171102090214],
    [0.15339722933643224, 0.020553733529856944],
    [0.16689529035208048, 0.008555606360818981],
    [0.16732832574459608, 0.008175399675001242],
    [0.16774621982653679, 0.00782081848842158],
    [0.1681461454615307, 0.0074906796663236274],
    [0.1685246603442488, 0.0071840438880237485],
    [0.16887752067098924, 0.006900243887930522],
    [0.16920292171212717, 0.006638705918387436],
    [0.16950460253225408, 0.0063980369068780294],
    [0.16978586875086982, 0.006176807488159487],
    [0.17005015866814935, 0.005973895107891071],
    [0.17030098877973635, 0.005788504996470994],
    [0.17054066192352893, 0.005620969933474621],
    [0.17077059636790887, 0.005470121247497837],
    [0.17099257422180436, 0.005333907762015818],
    [0.17120611346159365, 0.005211257776698136],
    [0.17140743386310878, 0.005102170973749331],
    [0.1715872393648468, 0.005010344206839238],
    [0.1717412137057366, 0.004939332456616872],
    [0.17187101944567443, 0.004888531921512109],
    [0.17198244593822173, 0.004855010168564458],
    [0.17208663075524816, 0.004832524218039946],
    [0.17219236036195854, 0.004814885214020498],
    [0.17229600175501908, 0.004802629473471271],
    [0.1723956033841732, 0.004796118588934909],
    [0.17302096545549503, 0.004775050361859285],
    [0.1731010117752599, 0.00477403316544707],
    [0.1731742387762352, 0.004775130799835239],
    [0.17323792045311176, 0.0047788879322168635],
    [0.1732912850851037, 0.004785848942666862],
    [0.17411223442634155, 0.004963725981452719],
    [0.1755595199481025, 0.005297870040004324],
    [0.7357142857142857, 0.2642857142857143],
    [0.7350000000000001, 0.265],
    [0.7346488968358192, 0.2653511031641809],
    [0.68, 0.32],
    [0.4649863329776333, 0.5339300530568315],
    [0.45804066564742263, 0.5408366291644023],
    [0.4510649409507672, 0.547766044129445],
    [0.4440624635823331, 0.5547139028085305],
    [0.4370364225938908, 0.5616757740493671],
    [0.42998862651243847, 0.568648891270804],
    [0.42292092670979625, 0.5756306883231875],
    [0.41583577470555944, 0.5826179680569763],
    [0.4087362557064234, 0.5896068688595312],
    [0.40162591883118104, 0.5965924219625618],
    [0.3945065487968888, 0.6035713367915974],
    [0.38737897795864384, 0.6105418024550163],
    [0.3802438354640651, 0.6175021521737047],
    [0.3731015438684574, 0.6244508597966612],
    [0.36595935734911894, 0.6313790808998491],
    [0.35881368668430313, 0.6382873365377527],
    [0.35166441129682047, 0.645172174245398],
    [0.3445131983554535, 0.652028209217844],
    [0.3373633328508565, 0.6588482901396885],
    [0.33021554535689746, 0.6656280254171493],
    [0.323066265382129, 0.6723673979687493],
    [0.3159143944489919, 0.6790634799909295],
    [0.30875992309265654, 0.6857120606067403],
    [0.3016037993957512, 0.6923077623715742],
    [0.2944502808943964, 0.6988420220223807],
    [0.2872924090802595, 0.7053162738882826],
    [0.2801289424815921, 0.7117247345691927],
    [0.2729576035109302, 0.7180621864167896],
    [0.26577508497118374, 0.7243239249298065],
    [0.25857750845525057, 0.7305066019097471],
    [0.2513634088707382, 0.7366055813624447],
    [0.24413255647382395, 0.7426139916813725],
    [0.23688472059830754, 0.7485244651747747],
    [0.22961967264964023, 0.7543290899027437],
    [0.22233660375820374, 0.7600199997408362],
    [0.21502955000576848, 0.7655950960606106],
    [0.20768998966657368, 0.7710547986603241],
    [0.20030879814494176, 0.7763994160506198],
    [0.19287609787772117, 0.781629216363077],
    [0.185390757399363, 0.7867277728206813],
    [0.17, 0.797],
    [0.1547220612157134, 0.8058635454256492],
    [0.14677321573836422, 0.8103946065478108],
    [0.13870234921423477, 0.8147743825949473],
    [0.13054566813839383, 0.8189278529094036],
    [0.12234736703370142, 0.822770399563869],
    [0.11416071960667966, 0.8262069597811889],
    [0.1060211073322406, 0.829178186631099],
    [0.09793975011055606, 0.8315926664987408],
    [0.08994173958533608, 0.8332889188959584],
    [0.08205339523580654, 0.8340903145049443],
    [0.07430242477337497, 0.8338030913402279],
    [0.06671588602703456, 0.8322737392838683],
    [0.05932553335198714, 0.8294257762965508],
    [0.0521766909052169, 0.8251635425825362],
    [0.045327984829413914, 0.819390800456081],
    [0.03885180240320427, 0.8120160213618157],
    [0.03282035752221749, 0.8029256729896401],
    [0.02727326242017004, 0.7921035028312634],
    [0.022244205694743918, 0.7796299232007713],
    [0.017766124205862953, 0.7656121544341962],
    [0.013870246085011185, 0.750186428038777],
    [0.010603290554259022, 0.7334129426515559],
    [0.007988395828653353, 0.7153415162558308],
    [0.006010913071696028, 0.6961200613362059],
    [0.004645713232555526, 0.6758984585992526],
    [0.0038585209003215433, 0.6548231511254019],
];

#[cfg(test)]
/// The signed distances (xy, inside positive) at which
/// [`guard_hard_cases`] places its pixels from each edge: across the
/// tolerance line at −1e-5, on the edge, and inside.
pub const GUARD_CASE_DISTANCES: [f64; 6] = [-2e-5, -1.1e-5, -1e-5, -0.9e-5, 0.0, 1e-5];

#[cfg(test)]
/// The luminances (`Y`, white 1) of [`guard_hard_cases`]' chromaticities:
/// near black, mid grey, white, and two stops above it.
pub const GUARD_CASE_LUMINANCES: [f64; 4] = [1e-4, 0.18, 1.0, 4.0];

#[cfg(test)]
/// The master's guard at its hardest (Pass 116d), as linear PixlRGB triples:
/// for every edge of the visible range, at its start, its middle and its
/// end (so every corner: the spectral ends where the purple line meets the
/// locus among them), a pixel at each of [`GUARD_CASE_DISTANCES`] from it,
/// at each of [`GUARD_CASE_LUMINANCES`]; Rec.2020's primaries and D65 at
/// each luminance, a primary also 1e-5 and 2e-5 past itself away from
/// white; and the light that isn't there: black, −0.0, `Y < 0`, and
/// `S < 0` with `Y > 0`. Every edge pixel first, in that order, so a test
/// can find each.
#[doc(hidden)]
pub fn guard_hard_cases() -> Vec<f32> {
    let from = hdr::invert(&rgb_to_xyz());
    let rgb =
        |xyz: [f64; 3]| [0, 1, 2].map(|r| (0..3).map(|c| from[r][c] * xyz[c]).sum::<f64>() as f32);
    let at = |[x, y]: [f64; 2], lum: f64| rgb([x / y * lum, lum, (1.0 - x - y) / y * lum]);
    let r = &VISIBLE_RANGE_XY;
    let mut out = Vec::new();
    for i in 0..r.len() {
        let (a, b) = (r[i], r[(i + 1) % r.len()]);
        let e = [b[0] - a[0], b[1] - a[1]];
        let len = e[0].hypot(e[1]);
        // Left of a → b is inside (`cross ≥ 0`).
        let inward = [-e[1] / len, e[0] / len];
        for t in [0.0, 0.5, 1.0] {
            let q = [a[0] + t * e[0], a[1] + t * e[1]];
            for d in GUARD_CASE_DISTANCES {
                for lum in GUARD_CASE_LUMINANCES {
                    out.extend(at([q[0] + d * inward[0], q[1] + d * inward[1]], lum));
                }
            }
        }
    }
    let rec2020 = [[0.708, 0.292], [0.170, 0.797], [0.131, 0.046]];
    for p in rec2020 {
        let away = [p[0] - D65_XY[0], p[1] - D65_XY[1]];
        let n = away[0].hypot(away[1]);
        for past in [0.0, 1e-5, 2e-5] {
            for lum in GUARD_CASE_LUMINANCES {
                out.extend(at(
                    [p[0] + past * away[0] / n, p[1] + past * away[1] / n],
                    lum,
                ));
            }
        }
    }
    for lum in GUARD_CASE_LUMINANCES {
        out.extend(at(D65_XY, lum));
    }
    out.extend([0.0, 0.0, 0.0, -0.0, -0.0, -0.0, 0.0, -0.0, 0.0]);
    out.extend(rgb([0.1, -0.01, 0.1]));
    out.extend(rgb([-0.5, 0.1, -0.5]));
    out
}

#[cfg(test)]
/// Every corner of the visible range pushed 1% further from white along
/// the line through it, at luminances 0.18, 1 and 4: pixels a saturation
/// pushes out exactly through a vertex, whose pull lands on that vertex
/// (Pass 116d: the device's pull once missed both edges there).
#[doc(hidden)]
pub fn guard_corner_cases() -> Vec<f32> {
    let from = hdr::invert(&rgb_to_xyz());
    let mut out = Vec::new();
    for v in VISIBLE_RANGE_XY {
        let [x, y] = [
            D65_XY[0] + 1.01 * (v[0] - D65_XY[0]),
            D65_XY[1] + 1.01 * (v[1] - D65_XY[1]),
        ];
        for lum in [0.18, 1.0, 4.0] {
            let xyz = [x / y * lum, lum, (1.0 - x - y) / y * lum];
            out.extend([0, 1, 2].map(|r| (0..3).map(|c| from[r][c] * xyz[c]).sum::<f64>() as f32));
        }
    }
    out
}

#[cfg(test)]
impl Guard {
    /// How far `v` (three channels) lies inside the guard's line, in xy:
    /// the smallest `cross / len + GUARD_TOLERANCE_XY` over the range's
    /// edges, so `≥ 0` is a colour; `+∞` for black and the quick accept,
    /// `−∞` where `Y ≤ 0` or `S ≤ 0`. For the GPU's tests (Pass 116d).
    #[doc(hidden)]
    pub fn margin(&self, v: &[f32]) -> f64 {
        if v.iter().all(|&c| c == 0.0) || self.in_rec2020(v) {
            return f64::INFINITY;
        }
        let [x, y, z] = self.xyz(v);
        let s = x + y + z;
        if y <= 0.0 || s <= 0.0 {
            return f64::NEG_INFINITY;
        }
        let p = [x / s, y / s];
        self.edges
            .iter()
            .map(|&(a, b, len)| cross(a, b, p) / len + GUARD_TOLERANCE_XY)
            .fold(f64::INFINITY, f64::min)
    }

    /// [`Guard::pull`] of a copy of `v`, for the GPU's tests (Pass 116d).
    #[doc(hidden)]
    pub fn pulled(&self, v: &[f32]) -> [f32; 3] {
        let mut out = [v[0], v[1], v[2]];
        self.pull(&mut out);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn white_is_d65_and_blue_weighs_below_zero() {
        let m = rgb_to_xyz();
        let white = [0, 1, 2].map(|r| m[r][0] + m[r][1] + m[r][2]);
        assert!((white[0] - 0.3127 / 0.3290).abs() < 1e-12);
        assert!((white[1] - 1.0).abs() < 1e-12);
        assert!((white[2] - (1.0 - 0.3127 - 0.3290) / 0.3290).abs() < 1e-12);
        let w = luma();
        assert!((w[0] - 0.337_744).abs() < 1e-6, "{w:?}");
        assert!((w[1] - 0.675_388).abs() < 1e-6, "{w:?}");
        assert!((w[2] + 0.013_132).abs() < 1e-6, "{w:?}");
    }

    /// The f64 matrices the engine uses are the exact ones proofs/pixlrgb
    /// proves things about (`Space.lean`: `M`, `MinvLit`): each entry within
    /// 4 ulp of its row's largest entry. Measured relative to a small entry
    /// itself the error is larger (Z's red weight, −5.1e-4, is built by
    /// cancellation and lands 130 ulp off, 1.5e-17 absolute); what a pixel
    /// sees is the row's error.
    #[test]
    fn the_matrices_are_the_proved_ones() {
        let exact_m: [[(i64, i64); 3]; 3] = [
            [
                (3556072964, 3782395547),
                (-6299396631, 37823955470),
                (477762118, 2701711105),
            ],
            [
                (25549611187, 75647910940),
                (51091666533, 75647910940),
                (-7095477, 540342221),
            ],
            [
                (-38652967, 75647910940),
                (201209229, 75647910940),
                (20555596869, 18911977735),
            ],
        ];
        let exact_inv: [[(i64, i64); 3]; 3] = [
            [
                (4719563562, 4831620875),
                (1166774812, 4831620875),
                (-753762688, 4831620875),
            ],
            [
                (-104999363, 214967125),
                (2630824483, 1934704125),
                (185531983, 1934704125),
            ],
            [
                (1956563, 1182579500),
                (-3800937, 1182579500),
                (1087656563, 1182579500),
            ],
        ];
        for (got, exact) in [
            (rgb_to_xyz(), exact_m),
            (hdr::invert(&rgb_to_xyz()), exact_inv),
        ] {
            for r in 0..3 {
                for c in 0..3 {
                    let (n, d) = exact[r][c];
                    let want = n as f64 / d as f64;
                    let row = exact[r].iter().map(|&(n, d)| (n as f64 / d as f64).abs());
                    let scale = row.fold(0.0, f64::max);
                    assert!(
                        (got[r][c] - want).abs() <= 4.0 * f64::EPSILON * scale,
                        "[{r}][{c}]: {} vs {want}",
                        got[r][c]
                    );
                }
            }
        }
    }

    #[test]
    fn rec2020_round_trips() {
        let there = hdr::mul(&from_rec2020(), &to_rec2020());
        for (i, row) in there.iter().enumerate() {
            for (j, &v) in row.iter().enumerate() {
                let want = if i == j { 1.0 } else { 0.0 };
                assert!((v - want).abs() < 1e-12, "{there:?}");
            }
        }
    }

    #[test]
    fn every_standard_spaces_primaries_are_positive() {
        // P3's and Rec.2020's red, published with x + y = 1, lie just past
        // the locus; the chosen triangle (option B) holds them anyway.
        for code in [1u8, 9, 12] {
            let m = from_primaries(hdr::primaries_of_code(code).unwrap());
            for c in 0..3 {
                for r in 0..3 {
                    assert!(m[r][c] > 0.0, "code {code}, primary {c}: {m:?}");
                }
            }
        }
        let adobe = from_primaries([[0.64, 0.33], [0.21, 0.71], [0.15, 0.06]]);
        assert!(adobe.iter().flatten().all(|&v| v > 0.0), "{adobe:?}");
    }

    /// A colour of chromaticity `xy` and luminance `y_lum`, in PixlRGB.
    fn at(xy: [f64; 2], y_lum: f64) -> [f32; 3] {
        let xyz = [
            xy[0] / xy[1] * y_lum,
            y_lum,
            (1.0 - xy[0] - xy[1]) / xy[1] * y_lum,
        ];
        let m = hdr::invert(&rgb_to_xyz());
        [0, 1, 2].map(|r| (0..3).map(|c| m[r][c] * xyz[c]).sum::<f64>() as f32)
    }

    fn chromaticity(g: &Guard, v: &[f32]) -> ([f64; 2], f64) {
        let [x, y, z] = g.xyz(v);
        ([x / (x + y + z), y / (x + y + z)], y)
    }

    #[test]
    fn the_quick_accept_never_calls_a_non_colour_a_colour() {
        let g = Guard::new();
        let mut state = 0x7078_6c72_6762u64;
        let mut next = move || {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
        };
        let from = from_rec2020();
        let (mut quick, mut slow) = (0usize, 0usize);
        for i in 0..400_000 {
            let v: [f32; 3] = if i % 2 == 0 {
                // Anywhere in a box around the range.
                std::array::from_fn(|_| (next() * 3.0 - 1.0) as f32)
            } else {
                // On Rec.2020's edges and corners, a channel within 1e-6 of 0.
                let mut r: [f64; 3] = std::array::from_fn(|_| next());
                r[i / 2 % 3] = (next() - 0.5) * 2e-6;
                if i % 6 == 1 {
                    r[(i / 2 + 1) % 3] = (next() - 0.5) * 2e-6;
                }
                std::array::from_fn(|k| (0..3).map(|c| from[k][c] * r[c]).sum::<f64>() as f32)
            };
            if g.in_rec2020(&v) {
                quick += 1;
                assert!(g.in_range(&v), "{v:?}");
            } else {
                slow += 1;
            }
        }
        assert!(quick > 100_000 && slow > 100_000, "{quick} {slow}");
    }

    #[test]
    fn the_guard_counts_the_range_and_its_tolerance_as_colours() {
        let g = Guard::new();
        assert!(g.colour(&[0.0; 3]));
        assert!(g.colour(&[1.0; 3]));
        // Every vertex, at three luminances.
        for &p in &VISIBLE_RANGE_XY {
            for y in [1e-4, 0.18, 4.0] {
                assert!(g.colour(&at(p, y)), "{p:?} at {y}");
            }
        }
        // Every standard primary (P3's and Rec.2020's red lie past the
        // locus).
        for code in [1u8, 9, 12] {
            for p in hdr::primaries_of_code(code).unwrap() {
                assert!(g.colour(&at(p, 0.5)), "code {code}: {p:?}");
            }
        }
        // Past an edge's middle, along its outward normal: inside the
        // tolerance a colour, beyond it not.
        let n = VISIBLE_RANGE_XY.len();
        for i in (0..n).step_by(7) {
            let (a, b) = (VISIBLE_RANGE_XY[i], VISIBLE_RANGE_XY[(i + 1) % n]);
            let len = (b[0] - a[0]).hypot(b[1] - a[1]);
            if len < 1e-3 {
                continue;
            }
            let out = [(b[1] - a[1]) / len, -(b[0] - a[0]) / len];
            let mid = [(a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0];
            let past = |d: f64| [mid[0] + d * out[0], mid[1] + d * out[1]];
            assert!(
                g.colour(&at(past(0.5 * GUARD_TOLERANCE_XY), 0.3)),
                "edge {i}"
            );
            assert!(
                !g.colour(&at(past(5.0 * GUARD_TOLERANCE_XY), 0.3)),
                "edge {i}"
            );
        }
        // PixlRGB's own primaries are not colours; a negative luminance is
        // not one.
        for c in 0..3 {
            let mut v = [0.0f32; 3];
            v[c] = 1.0;
            assert!(!g.colour(&v), "primary {c}");
        }
        assert!(!g.colour(&[-0.1, -0.1, 0.5]));
    }

    #[test]
    fn a_pull_keeps_luminance_and_the_line_from_white() {
        let g = Guard::new();
        let white = D65_XY;
        let mut checked = 0;
        for k in 0..72 {
            let angle = f64::from(k) * 5f64.to_radians();
            for reach in [0.3, 0.6, 1.2] {
                let xy = [
                    white[0] + reach * angle.cos(),
                    white[1] + reach * angle.sin(),
                ];
                if xy[1] <= 0.01 {
                    continue;
                }
                let mut v = at(xy, 0.4);
                if g.colour(&v) {
                    continue;
                }
                let (before, y0) = chromaticity(&g, &v);
                g.pull(&mut v);
                let (after, y1) = chromaticity(&g, &v);
                assert!(g.colour(&v), "{xy:?} pulled to {after:?}");
                assert!((y1 - y0).abs() < 1e-6 * y0, "{y0} → {y1}");
                // On the line from white, between white and where it was.
                let side = cross(white, before, after);
                assert!(side.abs() < 1e-6, "{xy:?}: {side:e}");
                let (d0, d1) = (
                    (before[0] - white[0]).hypot(before[1] - white[1]),
                    (after[0] - white[0]).hypot(after[1] - white[1]),
                );
                assert!(d1 < d0, "{xy:?}");
                // On the edge: a step further out is no colour.
                let further = [
                    white[0] + (after[0] - white[0]) * (1.0 + 1e-3),
                    white[1] + (after[1] - white[1]) * (1.0 + 1e-3),
                ];
                assert!(
                    !g.colour(&at(further, 0.4)),
                    "{xy:?}: {after:?} is not the edge"
                );
                checked += 1;
            }
        }
        assert!(checked > 100, "{checked}");
        // No light: black. So is a pull f32 cannot hold: the least
        // subnormal red rounds back onto itself, still no colour.
        for mut v in [
            [0.0f32, 0.0, 1.0],
            [f32::from_bits(1), 0.0, 0.0],
            [0.0, f32::from_bits(1), 0.0],
        ] {
            g.pull(&mut v);
            assert_eq!(v, [0.0; 3]);
        }
    }

    #[test]
    fn the_guard_moves_only_what_a_step_pushed_out() {
        let g = Guard::new();
        // Colours, a non-colour from the start (noise below black), and a
        // pixel count that is not a multiple of 64.
        let pixels = 64 * 70 + 13;
        let before: Vec<f32> = (0..pixels)
            .flat_map(|i| match i % 5 {
                0 => [0.01f32, -0.004, 0.002],
                _ => {
                    let t = i as f32 / pixels as f32;
                    [0.2 + 0.5 * t, 0.3, 0.6 - 0.4 * t]
                }
            })
            .collect();
        let colours = g.colours(&before, 3);
        // A step: a strong saturation boost about each pixel's luminance.
        let w = luma();
        let mut after = before.clone();
        for px in after.as_chunks_mut::<3>().0 {
            let y = w[0] * px[0] + w[1] * px[1] + w[2] * px[2];
            for c in px.iter_mut() {
                *c = y + 4.0 * (*c - y);
            }
        }
        let stepped = after.clone();
        let (now, pulled) = g.after(&mut after, &colours, 1);
        assert!(pulled > 500, "{pulled}");
        for i in 0..pixels {
            let (b, s, a) = (
                &before[i * 3..][..3],
                &stepped[i * 3..][..3],
                &after[i * 3..][..3],
            );
            let was = colours[i / 64] >> (i % 64) & 1 == 1;
            assert_eq!(was, !i.is_multiple_of(5), "{i}: {b:?}");
            if !was || g.colour(s) {
                assert!(
                    a.iter().zip(s).all(|(x, y)| x.to_bits() == y.to_bits()),
                    "{i}"
                );
            } else {
                assert_ne!(a, s, "{i}");
            }
            assert_eq!(now[i / 64] >> (i % 64) & 1 == 1, was || g.colour(s), "{i}");
            assert!(!was || g.colour(a), "{i}: {a:?}");
        }
        // The same at any thread count, and a second pass moves nothing.
        for threads in [2, 7, 28] {
            let mut again = stepped.clone();
            assert_eq!(
                g.after(&mut again, &colours, threads),
                (now.clone(), pulled)
            );
            assert_eq!(
                again.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                after.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );
            assert_eq!(g.colours(&stepped, threads), g.colours(&stepped, 1));
        }
        let mut twice = after.clone();
        assert_eq!(g.after(&mut twice, &now, 4).1, 0);
        assert_eq!(twice, after);
    }

    /// The device's lines, evaluated in f64, decide every hard case as
    /// `Guard::colour` does, and the cases straddle the tolerance line.
    #[test]
    fn the_device_tables_decide_as_the_guard() {
        let g = Guard::new();
        let t = g.device_tables();
        let row =
            |m: &Mat3, r: usize, v: &[f32]| (0..3).map(|c| m[r][c] * f64::from(v[c])).sum::<f64>();
        let decide = |v: &[f32]| -> bool {
            if v.iter().all(|&c| c == 0.0) || (0..3).all(|r| row(&t.to_rec2020, r, v) >= 0.0) {
                return true;
            }
            let (x, y) = (row(&t.to_xyz, 0, v), row(&t.to_xyz, 1, v));
            let s = x + y + row(&t.to_xyz, 2, v);
            if y <= 0.0 || s <= 0.0 {
                return false;
            }
            let inside = |l: &[f64; 3]| l[0] * y - l[1] * x - l[2] * s >= 0.0;
            t.inner.iter().all(inside) || t.edges.iter().all(inside)
        };
        let cases = guard_hard_cases();
        let mut colours = [0usize; 6];
        for (i, v) in cases.as_chunks::<3>().0.iter().enumerate() {
            assert_eq!(decide(v), g.colour(v), "case {i}: {v:?}");
            // The edges' middles (t = 0.5) at luminance 0.18, by distance.
            let per_edge = 3 * 6 * 4;
            if i < VISIBLE_RANGE_XY.len() * per_edge && (i % per_edge) / 24 == 1 && i % 4 == 1 {
                colours[(i % 24) / 4] += usize::from(g.colour(v));
            }
        }
        let n = VISIBLE_RANGE_XY.len();
        // −2e-5 and −1.1e-5 are outside the tolerance; −0.9e-5 and inward
        // are colours; −1e-5 is on the line, either way.
        assert_eq!(colours[0], 0);
        assert_eq!(colours[1], 0);
        assert_eq!(&colours[3..], &[n, n, n]);
    }
}
