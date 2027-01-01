// The tone and master kernels of the grade family (`src/gpu/master.rs`
// packs their words), each a CPU function transcribed into f32, in place
// on the RGB buffer `px`: ToneMap (`hdr::tone_map`), Expand
// (`hdr::bt2446a`), PeakLimit (`hdr::Limit`), the master's final guard (`Guard::clip`, guard.wgsl's
// maths), the hold to a ceiling or to white (`master::hold`), the gamut
// compression (`master::compress_gamut`), their measures as histograms
// (`measure_peak`, `measure_reach`: integer counts, exact), PIXL's look and
// a DCP's tone curve (`raw::look`).
//
// The CPU runs the ICtCp path and the limit in f64; here they are f32. Every
// decision the CPU makes on them (inside the knee, past the boundary) sits
// where the map is continuous (the identity meets the roll-off with slope
// 1, a hold meets its path at κ), so a decision taken the other way moves a
// sample by a rounding, which the Pointwise bar holds; no compensated sum
// is needed (item 83 governs the guard, which runs on its own words).

const WHITE: f32 = 203.0; // master::WHITE_NITS
const ROLL_OFF_MIX: f32 = 0.5; // master::ROLL_OFF_MIX
const PATH_TO_WHITE: f32 = 0.2; // master::PATH_TO_WHITE
const FIT_TOLERANCE: f32 = 1.0 / 131072.0; // master::FIT_TOLERANCE
// What the CPU's infinity (a path point with no luminance) stands as: far
// past any colour, and finite, so no product in a search overflows.
const FAR: f32 = 1e30;

fn row3(at: u32, r: u32, v: vec3<f32>) -> f32 {
    let o = at + 3u * r;
    return word(o) * v.x + word(o + 1u) * v.y + word(o + 2u) * v.z;
}

// A 3 × 3 matrix by rows at `at` times `v`, each row summed left to right
// (`hdr::apply_matrix`, `master::apply3`).
fn mat_at(at: u32, v: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(row3(at, 0u, v), row3(at, 1u, v), row3(at, 2u, v));
}

fn max3(v: vec3<f32>) -> f32 {
    return max(max(v.x, v.y), v.z);
}

fn min3(v: vec3<f32>) -> f32 {
    return min(min(v.x, v.y), v.z);
}

// master.rs's `smoothstep` (clamped, unlike grade_run's).
fn master_smoothstep(lo: f32, hi: f32, x: f32) -> f32 {
    let t = clamp((x - lo) / (hi - lo), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

// master.rs's `pq_signal` and `pq_nits` (held at 0 below, open above).
fn ic_pq_signal(nits: f32) -> f32 {
    return pq_signal_of(max(nits, 0.0) / 10000.0);
}

fn ic_pq_nits(e: f32) -> f32 {
    return 10000.0 * pq_light_of(e);
}

// `hdr::Limit::apply` from its seven words at `at` (`Limit::words`): the
// sample in nits through the limit, and 1.0 when the limit changed it.
fn limit_apply(v: f32, at: u32) -> vec2<f32> {
    let peak = word(at + 1u);
    if (p[at] == 0u) {
        return vec2<f32>(clamp(v, 0.0, peak), select(0.0, 1.0, v > peak));
    }
    if (v <= word(at + 2u)) {
        return vec2<f32>(max(v, 0.0), 0.0);
    }
    if (v >= word(at + 3u)) {
        return vec2<f32>(peak, 1.0);
    }
    let s = word(at + 4u);
    let ks = word(at + 5u);
    let m = word(at + 6u);
    let e = hdr_pq_inverse(v) / s;
    let t = (e - ks) / (1.0 - ks);
    let t2 = t * t;
    let t3 = t * t * t;
    let e2 = (2.0 * t3 - 3.0 * t2 + 1.0) * ks + (t3 - 2.0 * t2 + t) * (1.0 - ks) + (-2.0 * t3 + 3.0 * t2) * m;
    return vec2<f32>(min(hdr_pq_eotf(e2 * s), peak), 1.0);
}

// ── ToneMap: `hdr::tone_map`'s curve ───────────────────────────────────────

fn hable(x: f32) -> f32 {
    return ((x * (0.15 * x + 0.10 * 0.50) + 0.20 * 0.02) / (x * (0.15 * x + 0.50) + 0.20 * 0.30)) - 0.02 / 0.30;
}

fn bt2390(e: f32, src_max: f32, tgt_max: f32) -> f32 {
    let e1 = e / src_max;
    let max_t = tgt_max / src_max;
    let ks = 1.5 * max_t - 0.5;
    var e2 = e1;
    if (!(e1 < ks || ks >= 1.0)) {
        let t = (e1 - ks) / (1.0 - ks);
        let t2 = t * t;
        let t3 = t * t * t;
        e2 = (2.0 * t3 - 3.0 * t2 + 1.0) * ks + (t3 - 2.0 * t2 + t) * (1.0 - ks) + (-2.0 * t3 + 3.0 * t2) * max_t;
    }
    return e2 * src_max;
}

// `Curve::at`.
fn tone_curve(v: f32) -> f32 {
    let goal = tone_map_target();
    switch tone_map_operator() {
        case 0u: {
            return clamp(v / goal, 0.0, 1.0);
        }
        case 1u: {
            let x = max(v / goal, 0.0);
            return min(x * (1.0 + x / tone_map_w2()) / (1.0 + x), 1.0);
        }
        case 2u: {
            let x = max(v / goal, 0.0);
            return clamp(hable(x) / tone_map_norm(), 0.0, 1.0);
        }
        default: {
            let e = hdr_pq_inverse(max(v, 0.0));
            return clamp(hdr_pq_eotf(bt2390(e, tone_map_src_max(), tone_map_tgt_max())) / goal, 0.0, 1.0);
        }
    }
}

// `Curve::scale`.
fn tone_scale(c: vec3<f32>, s: f32) -> vec3<f32> {
    var k = 1.0 / tone_map_target();
    if (s > 0.0) {
        k = tone_curve(s) / s;
    }
    return c * k;
}

// ToneMap's node: into Rec.2020 in nits, the curve by `mode` (0 per
// channel, 1 the brightest channel, 2 the luminance), back.
fn tone_map(i: u32) {
    var c = mat_at(tone_map_to_2020_at(), pixel) * WHITE;
    switch tone_map_mode() {
        case 0u: {
            c = vec3<f32>(tone_curve(c.x), tone_curve(c.y), tone_curve(c.z));
        }
        case 1u: {
            c = tone_scale(c, max3(c));
        }
        default: {
            c = tone_scale(c, weighed(c, tone_map_luma()));
        }
    }
    pixel = mat_at(tone_map_from_2020_at(), c);
}

// ── Expand and PeakLimit ───────────────────────────────────────────────────

// BT.2446-1 Method A on one pixel (`bt2446a_pixel`).
fn bt2446a(px: vec3<f32>) -> vec3<f32> {
    let r = pow0(clamp(px.x, 0.0, 1.0), 1.0 / 2.4);
    let g = pow0(clamp(px.y, 0.0, 1.0), 1.0 / 2.4);
    let b = pow0(clamp(px.z, 0.0, 1.0), 1.0 / 2.4);
    let y = 0.2627 * r + 0.6780 * g + 0.0593 * b;
    let cb0 = (b - y) / 1.8814;
    let cr0 = (r - y) / 1.4746;
    let y2 = 255.0 * y;
    var y_hdr = 0.0;
    if (y2 > 0.0) {
        var e = 2.8305e-6 * y2 * y2 - 7.4622e-4 * y2 + 1.2528;
        if (y2 <= 70.0) {
            e = 1.8712e-5 * y2 * y2 - 2.7334e-3 * y2 + 1.3141;
        }
        y_hdr = pow(y2, e);
    }
    var sc = 1.0;
    if (y > 0.0) {
        sc = 1.075 * y_hdr / y;
    }
    let cb = cb0 * sc;
    let cr = cr0 * sc;
    let rr = y_hdr + 1.4746 * cr;
    let gg = y_hdr - 0.16455 * cb - 0.57135 * cr;
    let bb = y_hdr + 1.8814 * cb;
    return vec3<f32>(
        pow0(clamp(rr, 0.0, 1000.0) / 1000.0, 2.4) * 1000.0,
        pow0(clamp(gg, 0.0, 1000.0) / 1000.0, 2.4) * 1000.0,
        pow0(clamp(bb, 0.0, 1000.0) / 1000.0, 2.4) * 1000.0,
    );
}

// Expand's node: `operator` 0 a scale where the samples are, 1 BT.2446 A on
// Rec.2020's channels.
fn expand(i: u32) {
    if (expand_operator() == 0u) {
        pixel = pixel * expand_scale();
        return;
    }
    let c = bt2446a(mat_at(expand_to_2020_at(), pixel));
    pixel = mat_at(expand_from_2020_at(), c / WHITE);
}

// PeakLimit's node: Rec.2020's channels in nits through the limit, each
// changed sample counted; a pixel with none is left as it is.
fn peak_limit(i: u32) {
    let c = mat_at(peak_limit_to_2020_at(), pixel) * WHITE;
    let at = peak_limit_limit_at();
    let r = limit_apply(c.x, at);
    let g = limit_apply(c.y, at);
    let b = limit_apply(c.z, at);
    let hits = u32(r.y + g.y + b.y);
    if (hits == 0u) {
        return;
    }
    atomicAdd(&bad[tally + peak_limit_counter()], hits);
    pixel = mat_at(peak_limit_from_2020_at(), vec3<f32>(r.x, g.x, b.x) / WHITE);
}

// ── The final guard: `Guard::clip` on guard.wgsl's words ────────────────────

// Every pixel that is not a colour pulled onto the range's edge (not a
// number: black), counted in the guard's pulls.
fn guard_clip(i: u32) {
    let c = pixel;
    if (finite(c) && is_colour(c)) {
        return;
    }
    if (finite(c)) {
        pixel = pull(c);
    } else {
        pixel = vec3<f32>(0.0, 0.0, 0.0);
    }
    let before = atomicAdd(&bad[tally + 1u], 1u);
    if (before == 0xffffffffu) {
        atomicAdd(&bad[tally + 2u], 1u);
    }
}

// ── The ICtCp path (`master::Ictcp`) from its table at `at` ─────────────────
// (`master.rs`'s `ictcp_words`): seven matrices of nine words (to Rec.2020,
// from it, to the output's primaries, LMS, LMS⁻¹, IPT, IPT⁻¹), then `T`, the
// master's luma (3) and whether the output's primaries are the master's.

fn ic_t(at: u32) -> f32 {
    return word(at + 63u);
}

fn ic_y(at: u32, c: vec3<f32>) -> f32 {
    return word(at + 64u) * c.x + word(at + 65u) * c.y + word(at + 66u) * c.z;
}

fn ic_forward(at: u32, v: vec3<f32>) -> vec3<f32> {
    let rgb = mat_at(at, v);
    let lms = mat_at(at + 27u, rgb * WHITE);
    return mat_at(at + 45u, vec3<f32>(ic_pq_signal(lms.x), ic_pq_signal(lms.y), ic_pq_signal(lms.z)));
}

fn ic_back(at: u32, ipt: vec3<f32>) -> vec3<f32> {
    let l = mat_at(at + 54u, ipt);
    let lms = vec3<f32>(ic_pq_nits(l.x), ic_pq_nits(l.y), ic_pq_nits(l.z));
    return mat_at(at + 9u, mat_at(at + 36u, lms) / WHITE);
}

// A pixel's path to its neutral: its intensity and chroma, and its luma.
struct Path {
    i: f32,
    ct: f32,
    cp: f32,
    y1: f32,
}

fn ic_path(at: u32, v: vec3<f32>) -> Path {
    let f = ic_forward(at, v);
    return Path(f.x, f.y, f.z, ic_y(at, v));
}

// `c(k)`, and in .w whether it has luminance (the CPU's infinity when not).
fn ic_at(at: u32, path: Path, k: f32) -> vec4<f32> {
    let c = ic_back(at, vec3<f32>(path.i, k * path.ct, k * path.cp));
    let yc = ic_y(at, c);
    if (yc > 0.0) {
        return vec4<f32>(c * path.y1 / yc, 1.0);
    }
    return vec4<f32>(FAR, FAR, FAR, 0.0);
}

fn ic_out(at: u32, c: vec4<f32>) -> vec3<f32> {
    return mat_at(at + 18u, c.xyz);
}

fn ic_top(at: u32, c: vec4<f32>) -> f32 {
    if (c.w == 0.0) {
        return FAR;
    }
    return max3(ic_out(at, c));
}

fn ic_outside(at: u32, c: vec4<f32>) -> f32 {
    if (c.w == 0.0) {
        return FAR;
    }
    let o = ic_out(at, c);
    return max(max3(o) - ic_t(at), -min3(o)) - FIT_TOLERANCE * ic_t(at);
}

fn ic_below(at: u32, c: vec4<f32>) -> f32 {
    if (c.w == 0.0) {
        return FAR;
    }
    return -min3(ic_out(at, c)) - FIT_TOLERANCE * ic_t(at);
}

// The function a search follows: 0 the top's excess over `T`, 1 the depth
// below the sides, 2 the distance outside the cube; at `shift + k`.
fn ic_along(at: u32, path: Path, kind: u32, shift: f32, k: f32) -> f32 {
    let c = ic_at(at, path, shift + k);
    switch kind {
        case 0u: {
            return ic_top(at, c) - ic_t(at);
        }
        case 1u: {
            return ic_below(at, c);
        }
        default: {
            return ic_outside(at, c);
        }
    }
}

// `master::boundary`: the Illinois method, at most 96 evaluations.
fn ic_boundary(at: u32, path: Path, kind: u32, shift: f32, reach: f32, f0: f32, f1: f32) -> f32 {
    var lo = 0.0;
    var f_lo = f0;
    var hi = reach;
    var f_hi = f1;
    let width = reach / 16777216.0;
    var side = 0;
    for (var n = 0u; n < 96u; n++) {
        if (hi - lo <= width) {
            break;
        }
        var k = (lo * f_hi - hi * f_lo) / (f_hi - f_lo);
        if (!(k > lo && k < hi)) {
            k = 0.5 * (lo + hi);
        }
        let v = ic_along(at, path, kind, shift, k);
        if (v <= 0.0) {
            lo = k;
            f_lo = v;
            if (side < 0) {
                f_hi = f_hi * 0.5;
            }
            side = -1;
        } else {
            hi = k;
            f_hi = v;
            if (side > 0) {
                f_lo = f_lo * 0.5;
            }
            side = 1;
        }
    }
    return lo;
}

// `Ictcp::reach`: the pixel's reach past `floor`, or 0 for none.
fn ic_reach(at: u32, v: vec3<f32>, floor: f32) -> f32 {
    let y1 = ic_y(at, v);
    if (!(y1 > 0.0 && y1 < ic_t(at))) {
        return 0.0;
    }
    let here = ic_below(at, vec4<f32>(v, 1.0));
    let outside = here > 0.0;
    if (!outside && floor >= 1.0) {
        return 0.0;
    }
    let path = ic_path(at, v);
    var c_b = 0.0;
    if (outside) {
        let f0 = ic_along(at, path, 1u, 0.0, 0.0);
        if (f0 > 0.0) {
            return 0.0;
        }
        c_b = ic_boundary(at, path, 1u, 0.0, 1.0, f0, here);
    } else {
        let reach = 1.0 / floor;
        let past = ic_along(at, path, 1u, 0.0, reach);
        if (past <= 0.0) {
            return 0.0;
        }
        c_b = 1.0 + ic_boundary(at, path, 1u, 1.0, reach - 1.0, here, past);
    }
    var r = FAR;
    if (c_b > 0.0) {
        r = 1.0 / c_b;
    }
    return select(0.0, r, r > floor);
}

// A colour of the path written back: the CPU's infinity where it has no
// luminance, so the device's check refuses it as the CPU's does.
fn ic_colour(c: vec4<f32>) -> vec3<f32> {
    if (c.w == 0.0) {
        // No constant: WGSL refuses an infinity it can see.
        let inf = opaque(3.4e38) * 2.0;
        return vec3<f32>(inf, inf, inf);
    }
    return c.xyz;
}

// ── The hold: `master::hold` (ceiling or display tone map) ──────────────────

fn master_hold(i: u32) {
    let at = master_hold_ictcp_at();
    let px = pixel;
    let y = ic_y(at, px);
    if (!(y > 0.0)) {
        return;
    }
    let t = ic_t(at);
    let o0 = mat_at(at + 18u, px);
    let n = y + ROLL_OFF_MIX * (max(max3(o0), y) - y);
    let lim = limit_apply(n * WHITE, master_hold_limit_at());
    var s = 1.0;
    if (lim.y == 1.0) {
        s = lim.x / WHITE / n;
    }
    let y1 = y * s;
    if (y1 >= t) {
        pixel = vec3<f32>(t, t, t);
        atomicAdd(&bad[tally + master_hold_counter()], 3u);
        return;
    }
    let v = px * s;
    let ov = mat_at(at + 18u, v);
    let room = t - y1;
    let r_line = max(max(max((ov.x - y1) / room, (ov.y - y1) / room), (ov.z - y1) / room), 0.0);
    let knee = master_hold_knee();
    var w = 0.0;
    if (knee < t) {
        w = master_smoothstep(knee, t, y1);
    }
    let kappa = 1.0 - PATH_TO_WHITE * w;
    if (r_line > 0.5 * kappa) {
        // `Ictcp::hold`: toward white along the path, from κ on.
        let path = ic_path(at, v);
        let reach = 1.0 / kappa;
        let top = ic_top(at, ic_at(at, path, reach));
        if (top > t) {
            let c_b = ic_boundary(at, path, 0u, 0.0, reach, path.y1 - t, top - t);
            var r = FAR;
            if (c_b > 0.0) {
                r = 1.0 / c_b;
            }
            var r1 = 1.0;
            if (kappa < 1.0) {
                r1 = kappa + (1.0 - kappa) * (1.0 - exp(-(r - kappa) / (1.0 - kappa)));
            }
            var held = ic_colour(ic_at(at, path, r1 * c_b));
            if (word(at + 67u) == 1.0) {
                held = min(held, vec3<f32>(t, t, t));
            }
            pixel = held;
            atomicAdd(&bad[tally + master_hold_counter()], 3u);
            return;
        }
    }
    if (lim.y == 1.0) {
        pixel = v;
        atomicAdd(&bad[tally + master_hold_counter()], 3u);
    }
}

// ── The gamut compression: `master::compress_gamut` ────────────────────────

// `Compression::map`.
fn compression(r: f32) -> f32 {
    let knee = gamut_compress_knee();
    let scale = gamut_compress_scale();
    if (r <= knee) {
        return r;
    }
    if (scale <= 0.0) {
        return min(r, 1.0);
    }
    let pw = gamut_compress_power();
    let x = (r - knee) / scale;
    return min(knee + scale * x / pow(1.0 + pow0(x, pw), 1.0 / pw), 1.0);
}

fn gamut_compress(i: u32) {
    let at = gamut_compress_ictcp_at();
    let px = pixel;
    let t = ic_t(at);
    let y = ic_y(at, px);
    if (!(y > 0.0 && y < t)) {
        return;
    }
    let ov = mat_at(at + 18u, px);
    var r_line = 0.0;
    for (var k = 0u; k < 3u; k++) {
        var down = 0.0;
        if (ov[k] < y) {
            down = (y - ov[k]) / y;
        }
        r_line = max(r_line, down);
    }
    let knee = gamut_compress_knee();
    if (r_line <= 0.5 * knee) {
        return;
    }
    let r = ic_reach(at, px, knee);
    if (r == 0.0) {
        return;
    }
    let path = ic_path(at, px);
    var k1 = compression(r) / r;
    let past = ic_outside(at, ic_at(at, path, k1));
    if (past > 0.0) {
        k1 = ic_boundary(at, path, 2u, 0.0, k1, ic_along(at, path, 2u, 0.0, 0.0), past);
    }
    let c = ic_at(at, path, k1);
    if (c.w == 1.0 && finite(c.xyz) && any(c.xyz != px)) {
        pixel = c.xyz;
        atomicAdd(&bad[tally + gamut_compress_counter()], 1u);
    }
}

// ── The measures: integer histograms in `words` ────────────────────────────

// `zero_words`: `p[0]` words of the scratch from `at` set to 0.
@compute @workgroup_size(256)
fn zero_words(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let i = pixel_index(gid, groups);
    if (i >= p[0]) {
        return;
    }
    atomicStore(&words[zero_words_at() + i], 0u);
}

// Whether pixel `i` shows anything: its alpha (after the colour) above 0.
fn shown(i: u32, alpha_on: u32) -> bool {
    return alpha_on == 0u || px[p[op_at] * 3u + i] > 0.0;
}

// `measure_peak`'s bins: bin `i` holds `(2^(L + i/B), 2^(L + (i + 1)/B)]`.
fn peak_bins(i: u32) {
    if (!shown(i, peak_bins_alpha_on())) {
        return;
    }
    let y = weighed(pixel, peak_bins_luma());
    var bin = 0u;
    if (y > 0.0) {
        let f = ceil((log2(y) - peak_bins_lowest()) * peak_bins_per_stop()) - 1.0;
        bin = u32(clamp(f, 0.0, f32(peak_bins_bins() - 1u)));
    }
    atomicAdd(&words[peak_bins_at() + bin], 1u);
}

// `measure_reach`'s bins: 0 for `r ≤ 1`, then `per_stop` a stop.
fn reach_bins(i: u32) {
    if (!shown(i, reach_bins_alpha_on())) {
        return;
    }
    let r = ic_reach(reach_bins_ictcp_at(), pixel, 1.0);
    var bin = 0u;
    if (r > 1.0) {
        let f = max(ceil(log2(r) * reach_bins_per_stop()), 1.0);
        bin = u32(min(f, f32(reach_bins_bins() - 1u)));
    }
    atomicAdd(&words[reach_bins_at() + bin], 1u);
}

// ── PIXL's look and a DCP's tone curve (`raw::look`) ────────────────────────

// DNG's HSV (`look.rs`'s, channels below 0 taken as 0).
fn dng_hsv(c0: vec3<f32>) -> vec3<f32> {
    let c = max(c0, vec3<f32>(0.0, 0.0, 0.0));
    let mx = max3(c);
    let d = mx - min3(c);
    if (mx <= 0.0 || d <= 0.0) {
        return vec3<f32>(0.0, 0.0, mx);
    }
    var h = (c.x - c.y) / d + 4.0;
    if (mx == c.x) {
        h = rem_euclid((c.y - c.z) / d, 6.0);
    } else if (mx == c.y) {
        h = (c.z - c.x) / d + 2.0;
    }
    return vec3<f32>(h * 60.0, d / mx, mx);
}

fn dng_rgb(hue: f32, s: f32, v: f32) -> vec3<f32> {
    let h = rem_euclid(hue, 360.0) / 60.0;
    let i = floor(h);
    let f = h - i;
    let pp = v * (1.0 - s);
    let q = v * (1.0 - s * f);
    let t = v * (1.0 - s * (1.0 - f));
    switch (u32(i)) {
        case 0u: { return vec3<f32>(v, t, pp); }
        case 1u: { return vec3<f32>(q, v, pp); }
        case 2u: { return vec3<f32>(pp, v, t); }
        case 3u: { return vec3<f32>(pp, q, v); }
        case 4u: { return vec3<f32>(t, pp, v); }
        default: { return vec3<f32>(v, pp, q); }
    }
}

// One table axis: the lower index, the upper, the weight of the upper.
fn look_axis(x: f32, n: u32) -> vec3<f32> {
    if (n <= 1u) {
        return vec3<f32>(0.0, 0.0, 0.0);
    }
    let f = clamp(x, 0.0, 1.0) * f32(n - 1u);
    let i = min(u32(floor(f)), n - 2u);
    return vec3<f32>(f32(i), f32(i + 1u), f - f32(i));
}

// `HueSatMap::lookup`, trilinear.
fn look_lookup(h: f32, s: f32, v: f32) -> vec3<f32> {
    let hd = master_look_hue();
    let sd = master_look_sat();
    let hf = rem_euclid(h, 360.0) / 360.0 * f32(hd);
    let h0 = u32(floor(hf));
    let ht = hf - f32(h0);
    let sa = look_axis(s, sd);
    let va = look_axis(v, master_look_val());
    var out = vec3<f32>(0.0, 0.0, 0.0);
    for (var a = 0u; a < 2u; a++) {
        let hi = (h0 + a) % hd;
        let hw = select(1.0 - ht, ht, a == 1u);
        for (var b = 0u; b < 2u; b++) {
            let si = u32(select(sa.x, sa.y, b == 1u));
            let sw = select(1.0 - sa.z, sa.z, b == 1u);
            for (var c = 0u; c < 2u; c++) {
                let vi = u32(select(va.x, va.y, c == 1u));
                let vw = select(1.0 - va.z, va.z, c == 1u);
                let w = hw * sw * vw;
                if (w != 0.0) {
                    let e = 3u * ((vi * hd + hi) * sd + si);
                    out += w * vec3<f32>(master_look_entries(e), master_look_entries(e + 1u), master_look_entries(e + 2u));
                }
            }
        }
    }
    return out;
}

// `HueSatMap::apply`.
fn look_table(rgb: vec3<f32>) -> vec3<f32> {
    let clamped = max(rgb, vec3<f32>(0.0, 0.0, 0.0));
    let hsv = dng_hsv(clamped);
    if (hsv.z <= 0.0) {
        return rgb;
    }
    let e = look_lookup(hsv.x, hsv.y, min(hsv.z, 1.0));
    if (e.x == 0.0 && e.y == 1.0 && e.z == 1.0) {
        return rgb;
    }
    let looked = dng_rgb(hsv.x + e.x, clamp(hsv.y * e.y, 0.0, 1.0), hsv.z * e.z);
    if (all(clamped == rgb)) {
        return looked;
    }
    return rgb + (looked - clamped);
}

// `LookTone::gain`.
fn look_gain(y: f32) -> f32 {
    if (!(y > 0.0)) {
        return 1.0;
    }
    let pivot = master_look_pivot();
    let c = master_look_contrast();
    let w = master_look_width();
    let x = log2(y / pivot);
    var x1 = x + c * w * tanh(x / w);
    if (master_look_shape() == 1u) {
        if (y >= 1.0) {
            return 1.0;
        }
        if (x > 0.0) {
            let xw = log2(1.0 / pivot);
            let t = x / xw;
            x1 = x + c * xw * t * (1.0 - t) * (1.0 - t);
        }
    }
    return pivot * exp2(x1) / y;
}

// `Look::apply`: the table in ProPhoto, then (a scene frame) the curve.
fn master_look(i: u32) {
    let px = pixel;
    var v = mat_at(master_look_from_prophoto_at(), look_table(mat_at(master_look_to_prophoto_at(), px)));
    if (master_look_tone_on() == 1u) {
        v = v * look_gain(weighed(v, master_look_luma()));
    }
    if (any(v != px) && finite(v)) {
        pixel = v;
        atomicAdd(&bad[tally + master_look_counter()], 1u);
    }
}

// `ToneCurve::eval`: linear between the points, held at the ends.
fn profile_eval(x0: f32) -> f32 {
    let x = clamp(x0, 0.0, 1.0);
    let n = profile_tone_count();
    for (var k = 1u; k < n; k++) {
        let ax = profile_tone_points(2u * k - 2u);
        let ay = profile_tone_points(2u * k - 1u);
        let bx = profile_tone_points(2u * k);
        let by = profile_tone_points(2u * k + 1u);
        if (x <= bx) {
            var t = 0.0;
            if (bx > ax) {
                t = (x - ax) / (bx - ax);
            }
            return ay + t * (by - ay);
        }
    }
    return profile_tone_points(2u * n - 1u);
}

// `ProfileTone::apply`: DNG's RGB tone on the clamped ProPhoto colour,
// its change added to the colour as it was.
fn profile_tone(i: u32) {
    let px = pixel;
    let pp = mat_at(profile_tone_to_prophoto_at(), px);
    let c = clamp(pp, vec3<f32>(0.0, 0.0, 0.0), vec3<f32>(1.0, 1.0, 1.0));
    // `apply_rgb`: the largest and smallest through the curve, the middle
    // between them as it was (ties as the CPU's stable sort leaves them: the
    // first largest, the last smallest).
    var hi = 0u;
    var lo: u32;
    for (var k = 1u; k < 3u; k++) {
        if (c[k] > c[hi]) {
            hi = k;
        }
    }
    lo = select(0u, 1u, hi == 0u);
    for (var k = 0u; k < 3u; k++) {
        if (k != hi && c[k] <= c[lo]) {
            lo = k;
        }
    }
    let mid = 3u - hi - lo;
    let h2 = profile_eval(c[hi]);
    let l2 = profile_eval(c[lo]);
    var m2 = h2;
    if (c[hi] > c[lo]) {
        m2 = l2 + (h2 - l2) * (c[mid] - c[lo]) / (c[hi] - c[lo]);
    }
    var t = vec3<f32>(0.0, 0.0, 0.0);
    t[hi] = h2;
    t[mid] = m2;
    t[lo] = l2;
    if (all(t == c)) {
        return;
    }
    let out = mat_at(profile_tone_from_prophoto_at(), pp + (t - c));
    if (any(out != px) && finite(out)) {
        pixel = out;
        atomicAdd(&bad[tally + profile_tone_counter()], 1u);
    }
}
