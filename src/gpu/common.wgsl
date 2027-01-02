
// Pure helpers both kernel families share (the grade's `grade.wgsl` and the
// graph's `graph.wgsl`), each a CPU function transcribed into f32. `curve`
// reads its four words from `p`, which each family binds at 0.

// Rust's `f32::rem_euclid`.
fn rem_euclid(a: f32, b: f32) -> f32 {
    let r = a % b;
    return select(r, r + abs(b), r < 0.0);
}

// grade_run's `smoothstep` (not WGSL's: its ends are inclusive here).
fn ramp(a: f32, b: f32, x: f32) -> f32 {
    if (x <= a) {
        return 0.0;
    }
    if (x >= b) {
        return 1.0;
    }
    let t = (x - a) / (b - a);
    return t * t * (3.0 - 2.0 * t);
}

// grade_run's `rgb_to_hsv`, of a non-negative triple.
fn rgb_to_hsv(c: vec3<f32>) -> vec3<f32> {
    let mx = max(max(c.x, c.y), c.z);
    let mn = min(min(c.x, c.y), c.z);
    let d = mx - mn;
    var s = 0.0;
    if (mx > 0.0) {
        s = d / mx;
    }
    var h = 0.0;
    if (d <= 0.0) {
        h = 0.0;
    } else if (mx == c.x) {
        h = 60.0 * rem_euclid((c.y - c.z) / d, 6.0);
    } else if (mx == c.y) {
        h = 60.0 * ((c.z - c.x) / d + 2.0);
    } else {
        h = 60.0 * ((c.x - c.y) / d + 4.0);
    }
    return vec3<f32>(rem_euclid(h, 360.0), s, mx);
}

// grade_run's `hsv_to_rgb`.
fn hsv_to_rgb(hue: f32, s: f32, v: f32) -> vec3<f32> {
    let h = rem_euclid(hue, 360.0) / 60.0;
    let c = v * s;
    let x = c * (1.0 - abs(rem_euclid(h, 2.0) - 1.0));
    let m = v - c;
    var rgb = vec3<f32>(c, 0.0, x);
    switch (u32(h)) {
        case 0u: { rgb = vec3<f32>(c, x, 0.0); }
        case 1u: { rgb = vec3<f32>(x, c, 0.0); }
        case 2u: { rgb = vec3<f32>(0.0, c, x); }
        case 3u: { rgb = vec3<f32>(0.0, x, c); }
        case 4u: { rgb = vec3<f32>(x, 0.0, c); }
        default: {}
    }
    return rgb + vec3<f32>(m, m, m);
}

// Rust's `powf` at 0 (0 for a positive exponent), which `pow` leaves
// undefined.
fn pow0(v: f32, e: f32) -> f32 {
    return select(pow(v, e), 0.0, v == 0.0);
}

const PQ_M1: f32 = 2610.0 / 16384.0;
const PQ_M2: f32 = 2523.0 / 4096.0 * 128.0;
const PQ_C1: f32 = 3424.0 / 4096.0;
const PQ_C3: f32 = 2392.0 / 4096.0 * 32.0;

// PQ in f32, about 1. Its base sits in 0.84..=1 and is raised to m2 (79), so
// a rounding of the base comes out 79 times larger. The distance from 1 keeps
// every bit instead: c2 - c3 = 1 - c1 makes it (c1 - 1)(1 - y) / (1 + c3 y)
// one way and exp(ln(e) / m2) - 1 the other, both by their series.
const PQ_GAP: f32 = 1.0 - PQ_C1;

// The light over 10 000 nits, 0 or more, as a signal.
fn pq_signal_of(light: f32) -> f32 {
    let y = pow0(light, PQ_M1);
    let t = PQ_GAP * (y - 1.0) / (1.0 + PQ_C3 * y);
    // ln(1 + t) = 2 atanh(t / (2 + t)), |t| <= 0.165.
    let s = t / (2.0 + t);
    let q = s * s;
    return exp(PQ_M2 * 2.0 * s * (1.0 + q * (1.0 / 3.0 + q * (1.0 / 5.0 + q * (1.0 / 7.0 + q / 9.0)))));
}

// A signal, 0 or more, as light over 10 000 nits.
fn pq_light_of(e: f32) -> f32 {
    // Below ln(c1) the numerator is held at 0.
    if (e <= 0.0) {
        return 0.0;
    }
    let l = log(e) / PQ_M2;
    if (l < -0.18) {
        return 0.0;
    }
    let d = l * (1.0 + l / 2.0 * (1.0 + l / 3.0 * (1.0 + l / 4.0 * (1.0 + l / 5.0 * (1.0 + l / 6.0 * (1.0 + l / 7.0))))));
    return pow0(max(PQ_GAP + d, 0.0) / (PQ_GAP - PQ_C3 * d), 1.0 / PQ_M1);
}

// hdr.rs's `pq_eotf` and `pq_inverse_eotf` (clamped to the signal's range).
fn hdr_pq_eotf(e: f32) -> f32 {
    return 10000.0 * pq_light_of(clamp(e, 0.0, 1.0));
}

fn hdr_pq_inverse(nits: f32) -> f32 {
    return pq_signal_of(clamp(nits / 10000.0, 0.0, 1.0));
}

// hdr.rs's `hlg_inverse_oetf` and `hlg_oetf`.
const HLG_A: f32 = 0.17883277;
const HLG_B: f32 = 0.28466892;
const HLG_C: f32 = 0.5599107;

fn hlg_scene(e0: f32) -> f32 {
    let e = clamp(e0, 0.0, 1.0);
    if (e <= 0.5) {
        return e * e / 3.0;
    }
    return (exp((e - HLG_C) / HLG_A) + HLG_B) / 12.0;
}

fn hlg_signal(s0: f32) -> f32 {
    let s = clamp(s0, 0.0, 1.0);
    if (s <= 1.0 / 12.0) {
        return sqrt(3.0 * s);
    }
    return HLG_A * log(12.0 * s - HLG_B) + HLG_C;
}

// `camera_log::Shape`: `c log2(a x + b) + d` above `cut`; below it (`toe` 0)
// the line `e x + f`, (1) the square `e (x - f)^2`, or (2) the line down to
// `low` and the logarithm mirrored from `low_d`.
struct CameraShape {
    a: f32,
    b: f32,
    c: f32,
    d: f32,
    cut: f32,
    toe: u32,
    e: f32,
    f: f32,
    low: f32,
    low_d: f32,
}

// LogC3 at one exposure index, its `c` as printed (for log10).
fn camera_log_c3(cut: f32, b: f32, c: f32, d: f32, e: f32, f: f32) -> CameraShape {
    return CameraShape(5.555556, b, c * 0.30102999566, d, cut, 0u, e, f, 0.0, 0.0);
}

// `CameraLog::shape`, by `CameraLog::row`; 0.30102999566 is log10(2).
fn camera_shape(row: u32) -> CameraShape {
    switch row {
        case 0u: {
            return CameraShape(1.0, 0.00964052, 0.08550479, 0.69336945, 0.01, 1u, 47.28711236, -0.05641088, 0.0, 0.0);
        }
        case 1u: {
            return CameraShape(1.0 / 0.19, 0.01 / 0.19, 261.5 / 1023.0 * 0.30102999566, 420.0 / 1023.0, 0.01125, 0u, (171.2102946929 - 95.0) / 0.01125 / 1023.0, 95.0 / 1023.0, 0.0, 0.0);
        }
        case 2u: {
            return CameraShape(1.0, 0.00873, 0.241514 * 0.30102999566, 0.598206, 0.01, 0u, 5.6, 0.125, 0.0, 0.0);
        }
        case 3u: {
            let a = (262144.0 - 16.0) / 117.45;
            let span = (1023.0 - 95.0) / 1023.0;
            let black = 95.0 / 1023.0;
            let low = -14.0 * black / span;
            let s = 7.0 * 0.69314718056 * exp2(7.0 + low) / (a * span);
            let t = (exp2(low + 6.0) - 64.0) / a;
            return CameraShape(a, 64.0, span / 14.0, black - 6.0 * span / 14.0, t, 0u, 1.0 / s, -t / s, 0.0, 0.0);
        }
        case 4u: {
            return CameraShape(14.98325 / 0.9, 1.0, 0.36726845 * 0.30102999566, 0.12240537, 0.014 * 0.9, 2u, 1.9754798 / 0.9, 0.12512219, -0.014 * 0.9, 0.12783901);
        }
        case 5u: {
            return camera_log_c3(0.005561, 0.080216, 0.269036, 0.381991, 5.842037, 0.092778);
        }
        case 6u: {
            return camera_log_c3(0.006208, 0.076621, 0.266007, 0.382478, 5.776265, 0.092782);
        }
        case 7u: {
            return camera_log_c3(0.006871, 0.072941, 0.262978, 0.382966, 5.710494, 0.092786);
        }
        case 8u: {
            return camera_log_c3(0.007622, 0.068768, 0.259627, 0.383508, 5.637732, 0.092791);
        }
        case 9u: {
            return camera_log_c3(0.008318, 0.064901, 0.256598, 0.383999, 5.571960, 0.092795);
        }
        case 10u: {
            return camera_log_c3(0.009031, 0.060939, 0.253569, 0.384493, 5.506188, 0.092800);
        }
        case 11u: {
            return camera_log_c3(0.009840, 0.056443, 0.250219, 0.385040, 5.433426, 0.092805);
        }
        case 12u: {
            return camera_log_c3(0.010591, 0.052272, 0.247190, 0.385537, 5.367655, 0.092809);
        }
        case 13u: {
            return camera_log_c3(0.011361, 0.047996, 0.244161, 0.386036, 5.301883, 0.092814);
        }
        case 14u: {
            return camera_log_c3(0.012235, 0.043137, 0.240810, 0.386590, 5.229121, 0.092819);
        }
        default: {
            return camera_log_c3(0.013047, 0.038625, 0.237781, 0.387093, 5.163350, 0.092824);
        }
    }
}

// `Shape::encode`, or (`back`) `Shape::decode`.
fn camera_curve(v: f32, row: u32, back: bool) -> f32 {
    let s = camera_shape(row);
    if (back) {
        var join = s.e * s.cut + s.f;
        if (s.toe == 1u) {
            join = s.e * (s.cut - s.f) * (s.cut - s.f);
        }
        if (v > join) {
            return (exp2((v - s.d) / s.c) - s.b) / s.a;
        }
        if (s.toe == 1u) {
            return sqrt(max(v, 0.0) / s.e) + s.f;
        }
        if (s.toe == 2u && v < s.e * s.low + s.f) {
            return (s.b - exp2((s.low_d - v) / s.c)) / s.a;
        }
        return (v - s.f) / s.e;
    }
    if (v > s.cut) {
        return s.c * log2(s.a * v + s.b) + s.d;
    }
    if (s.toe == 1u) {
        let t = max(v - s.f, 0.0);
        return s.e * t * t;
    }
    if (s.toe == 2u && v < s.low) {
        return s.low_d - s.c * log2(s.b - s.a * v);
    }
    return s.e * v + s.f;
}

// One channel through the curve whose four words are p[at..at + 4], the
// kind first (`cms::CurveWords` lists them): 0 a power (exponent, –,
// carries a negative), 1 sRGB, 2 sRGB reversed (–, its toe's end), 3 the
// identity, 4 light to a PQ signal (white) and 5 back, 6 light to the
// effects' tone scale (white, top) and 7 back, 8 ACEScct and 9 back, 10
// DaVinci Intermediate and 11 back, 12 PixlLog (gain, ln(1 + gain · peak))
// and 13 back, 16 a camera's log (its row of `camera_shape`) and 17 back.
// Kinds 14 and 15 take a whole colour (`curves_of`).
fn curve(v: f32, at: u32) -> f32 {
    switch p[at] {
        case 0u: {
            if (v < 0.0) {
                return select(0.0, v, p[at + 3u] == 1u);
            }
            if (v == 0.0) {
                return 0.0;
            }
            return pow(v, word(at + 1u));
        }
        case 1u: {
            if (v >= SRGB_BREAK) {
                let e = SRGB_A * v + SRGB_B;
                if (e > 0.0) {
                    return pow(e, SRGB_GAMMA);
                }
                return 0.0;
            }
            return v * SRGB_C;
        }
        case 2u: {
            if (v >= word(at + 2u)) {
                return (pow(v, SRGB_INV_GAMMA) - SRGB_B) / SRGB_A;
            }
            return v / SRGB_C;
        }
        case 4u: {
            return hdr_pq_inverse(v * word(at + 1u));
        }
        case 5u: {
            return hdr_pq_eotf(v) / word(at + 1u);
        }
        case 6u: {
            return sign(v) * hdr_pq_inverse(abs(v) * word(at + 1u)) / word(at + 2u);
        }
        case 7u: {
            return sign(v) * hdr_pq_eotf(abs(v) * word(at + 2u)) / word(at + 1u);
        }
        case 8u: {
            if (v <= 0.0078125) {
                return 10.5402377416545 * v + 0.0729055341958355;
            }
            return (log2(v) + 9.72) / 17.52;
        }
        case 9u: {
            if (v <= 0.155251141552511) {
                return (v - 0.0729055341958355) / 10.5402377416545;
            }
            return min(exp2(v * 17.52 - 9.72), 65504.0);
        }
        case 10u: {
            if (v <= 0.00262409) {
                return v * 10.44426855;
            }
            return (log2(v + 0.0075) + 7.0) * 0.07329248;
        }
        case 11u: {
            if (v <= 0.02740668) {
                return v / 10.44426855;
            }
            return exp2(v / 0.07329248 - 7.0) - 0.0075;
        }
        case 12u: {
            return sign(v) * log(1.0 + word(at + 1u) * abs(v)) / word(at + 2u);
        }
        case 13u: {
            return sign(v) * (exp(abs(v) * word(at + 2u)) - 1.0) / word(at + 1u);
        }
        case 16u, 17u: {
            return camera_curve(v, p[at + 1u], p[at] == 17u);
        }
        default: {
            return v;
        }
    }
}

// A colour through the curve at p[at..at + 4]: per channel, or for HLG
// (white, peak, system gamma) the whole colour through BT.2100's OOTF: 14
// light to its signal, 15 back.
fn curves_of(c: vec3<f32>, at: u32) -> vec3<f32> {
    let kind = p[at];
    if (kind < 14u || kind >= 16u) {
        return vec3<f32>(curve(c.x, at), curve(c.y, at), curve(c.z, at));
    }
    let rec2020 = vec3<f32>(0.2627, 0.6780, 0.0593);
    let white = word(at + 1u);
    let peak = word(at + 2u);
    let gamma = word(at + 3u);
    if (kind == 14u) {
        let nits = max(c * white, vec3<f32>(0.0, 0.0, 0.0));
        let yd = dot(rec2020, nits);
        if (!(yd >= 1.1754944e-38)) {
            return vec3<f32>(0.0, 0.0, 0.0);
        }
        let gain = peak * pow(pow(yd / peak, 1.0 / gamma), gamma - 1.0);
        let s = nits / gain;
        return vec3<f32>(hlg_signal(s.x), hlg_signal(s.y), hlg_signal(s.z));
    }
    let s = vec3<f32>(hlg_scene(c.x), hlg_scene(c.y), hlg_scene(c.z));
    let ys = dot(rec2020, s);
    if (!(ys > 0.0)) {
        return vec3<f32>(0.0, 0.0, 0.0);
    }
    return s * (peak * pow(ys, gamma - 1.0)) / white;
}

// A colour through the move whose 18 words are at `at` (`cms::MoveWords`):
// a curve, a matrix when its switch is on, a curve.
fn move_through(v: vec3<f32>, at: u32) -> vec3<f32> {
    var c = curves_of(v, at);
    if (p[at + 4u] == 1u) {
        let r = vec3<f32>(word(at + 5u), word(at + 6u), word(at + 7u));
        let g = vec3<f32>(word(at + 8u), word(at + 9u), word(at + 10u));
        let b = vec3<f32>(word(at + 11u), word(at + 12u), word(at + 13u));
        c = vec3<f32>(dot(r, c), dot(g, c), dot(b, c));
    }
    return curves_of(c, at + 14u);
}

// grade_run's `band_weight` of a distance `d`, the band's on, centre, width
// and softness at p[at..at + 4].
fn key_band(d: f32, at: u32) -> f32 {
    let half = word(at + 2u) / 2.0;
    let softness = word(at + 3u);
    if (d <= half) {
        return 1.0;
    }
    if (softness <= 0.0 || d >= half + softness) {
        return 0.0;
    }
    let t = 1.0 - (d - half) / softness;
    return t * t * (3.0 - 2.0 * t);
}

fn key_hue(hue: f32, at: u32) -> f32 {
    let d = rem_euclid(hue - word(at + 1u), 360.0);
    return key_band(min(d, 360.0 - d), at);
}

// grade_run's `key_weight` of a colour (or, `colour` false, of a grey three
// times, which has no hue) of luma `l`: the hue's, saturation's and luma's
// bands at `at`.
fn key_weight(c: vec3<f32>, colour: bool, l: f32, at: u32) -> f32 {
    var w = 1.0;
    if (colour) {
        let hsv = rgb_to_hsv(c);
        if (word(at) == 1.0) {
            if (hsv.z <= 0.0 || hsv.y <= 0.0) {
                return 0.0;
            }
            w *= key_hue(hsv.x, at);
        }
        if (word(at + 4u) == 1.0) {
            w *= key_band(abs(hsv.y - word(at + 5u)), at + 4u);
        }
    }
    if (word(at + 8u) == 1.0) {
        w *= key_band(abs(l - word(at + 9u)), at + 8u);
    }
    return w;
}

// `detail::reflect`: a coordinate mirrored about the first and last samples.
fn mirrored(k: i32, n: i32) -> i32 {
    if (n <= 1) {
        return 0;
    }
    let period = 2 * (n - 1);
    var r = k % period;
    if (r < 0) {
        r += period;
    }
    if (r >= n) {
        r = period - r;
    }
    return r;
}

// grade_run's `in_gamut`: a negative channel to 0 (−0.0 stays as it was).
fn in_gamut(c: vec3<f32>) -> vec3<f32> {
    return select(c, vec3<f32>(0.0, 0.0, 0.0), c < vec3<f32>(0.0, 0.0, 0.0));
}

// 64-bit words as (low, high), for the CPU's SplitMix64 hashes.
fn mul_wide(a: u32, b: u32) -> vec2<u32> {
    let a0 = a & 0xffffu;
    let a1 = a >> 16u;
    let b0 = b & 0xffffu;
    let b1 = b >> 16u;
    let p00 = a0 * b0;
    let p01 = a0 * b1;
    let p10 = a1 * b0;
    let mid = (p00 >> 16u) + (p01 & 0xffffu) + (p10 & 0xffffu);
    return vec2<u32>((p00 & 0xffffu) | (mid << 16u), a1 * b1 + (p01 >> 16u) + (p10 >> 16u) + (mid >> 16u));
}

fn mul64(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    let w = mul_wide(a.x, b.x);
    return vec2<u32>(w.x, w.y + a.x * b.y + a.y * b.x);
}

// `z >> n` for 0 < n < 32.
fn shr64(z: vec2<u32>, n: u32) -> vec2<u32> {
    return vec2<u32>((z.x >> n) | (z.y << (32u - n)), z.y >> n);
}

// SplitMix64's finaliser (effects.rs's `mix64`).
fn mix64(z0: vec2<u32>) -> vec2<u32> {
    var z = mul64(z0 ^ shr64(z0, 30u), vec2<u32>(0x1ce4e5b9u, 0xbf58476du));
    z = mul64(z ^ shr64(z, 27u), vec2<u32>(0x133111ebu, 0x94d049bbu));
    return z ^ shr64(z, 31u);
}

fn add64(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    let lo = a.x + b.x;
    return vec2<u32>(lo, a.y + b.y + select(0u, 1u, lo < a.x));
}

// `a + b` of 96-bit two's complement, low limb first.
fn i96_add(a: vec3<u32>, b: vec3<u32>) -> vec3<u32> {
    let lo = a.x + b.x;
    let c0 = u32(lo < a.x);
    let mid = a.y + b.y;
    let c1 = u32(mid < a.y);
    let mid2 = mid + c0;
    let c2 = u32(mid2 < mid);
    return vec3<u32>(lo, mid2, a.z + b.z + c1 + c2);
}

// A stretch of a running sum along a row, one sample a thread of a group
// (`feather.wgsl`'s `pass_x`, `dehaze.wgsl`'s `box_rows`): the threads are
// neighbouring samples, so what they read and write lies together. A 64-bit
// sum is the low two limbs of a 96-bit one.
var<workgroup> stretch: array<vec3<u32>, 256>;

// The pixel of thread `t` over rows of `w` in blocks of `sides`, a workgroup
// of 256 each (`blocked`, which counts them); past the picture for a thread
// that has none.
fn block_pixel(t: u32, w: u32, sides: vec2<u32>) -> vec2<u32> {
    let across = (w + sides.x - 1u) / sides.x;
    let block = t / 256u;
    let k = t % 256u;
    return vec2<u32>(block % across, block / across) * sides + vec2<u32>(k % sides.x, k / sides.x);
}

// `stretch[j]` becomes the sum of `stretch[0..=j]`, by sixteens: sixteen
// threads sum a block each, one sums the blocks' totals, then each thread
// adds the total of the blocks before its own. Every thread of the group
// calls it, and may read the whole of `stretch` when it returns.
fn prefix_stretch(j: u32) {
    // Every thread's own sample is there before any is summed.
    workgroupBarrier();
    if (j < 16u) {
        for (var k = 16u * j + 1u; k < 16u * j + 16u; k++) {
            stretch[k] = i96_add(stretch[k - 1u], stretch[k]);
        }
    }
    workgroupBarrier();
    if (j == 0u) {
        for (var k = 31u; k < 256u; k += 16u) {
            stretch[k] = i96_add(stretch[k - 16u], stretch[k]);
        }
    }
    workgroupBarrier();
    // A block's last sample holds its total already, and is only read here.
    if (j >= 16u && j % 16u != 15u) {
        stretch[j] = i96_add(stretch[(j & 0xf0u) - 1u], stretch[j]);
    }
    workgroupBarrier();
}
