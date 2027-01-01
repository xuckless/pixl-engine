
// Dehaze on the device (Pass 116e, part 2): `detail::dehaze_held` with its
// atmospheric light given, transcribed.
//
// The box means are the CPU's exactly. `detail::box_mean` sums each sample
// on a 2^48 fixed-point grid in i128 and rounds the mean once to f32; here
// the same sums are 96-bit integers in three u32 limbs (`x` lowest,
// two's complement), and the mean `sum / (count · 2^48)` is divided out in
// integers and rounded to nearest-even in integers. Integer arithmetic is
// out of fast math's reach (item 83), and an exact sum is a function of its
// taps alone, so a region's box mean is the frame's wherever it holds the
// whole window. The CPU's own last step (an f64 product rounded to f32) is
// the correctly rounded mean but within about 2^-29 of a tie.

// ── The atmospheric light's candidates ───────────────────────────────────────
//
// `detail::atmospheric_light` up to the choosing, which the CPU does over what
// is listed here. The dark channel and its patch minimum are exact minima by
// key (`exact_min`), so no float arithmetic, flush or fast math touches a key
// (item 83). No NaN reaches them: every written sample is a number.
//
// The u32 scratch: the cut's bucket at 0, how many pixels reach it at 1, the
// list from 2 (five words a pixel: index, key, r, g, b), then the histograms.

// `detail::order_key`, from the float's bits: a `u32` that orders like the
// float, one key for both zeros.
fn light_key(b: u32) -> u32 {
    let z = select(b, 0u, b == 0x80000000u);
    return select(z | 0x80000000u, ~z, (z & 0x80000000u) != 0u);
}

// The smaller of two samples by key: one of the two, bit for bit.
fn exact_min(a: f32, b: f32) -> f32 {
    return select(a, b, light_key(bitcast<u32>(b)) < light_key(bitcast<u32>(a)));
}

// Each pixel's smallest channel. p: [n, T].
@compute @workgroup_size(256)
fn light_dark(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let i = pixel_index(gid, groups);
    if (i >= p[0]) {
        return;
    }
    let c = 3u * i;
    planes[p[1] + i] = exact_min(exact_min(px[c], px[c + 1u]), px[c + 2u]);
}

// The patch minimum's keys counted by their top 8 and top 16 bits.
// p: [n, T, heads, bins].
@compute @workgroup_size(256)
fn light_hist(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let i = pixel_index(gid, groups);
    if (i >= p[0]) {
        return;
    }
    let key = light_key(bitcast<u32>(planes[p[1] + i]));
    atomicAdd(&words[p[2] + (key >> 24u)], 1u);
    atomicAdd(&words[p[3] + (key >> 16u)], 1u);
}

// The bucket of the top 16 bits the cut falls in: the highest from which
// `take` pixels are at or above, found in its top 8 bits first.
// p: [1, heads, bins, take].
@compute @workgroup_size(256)
fn light_cut(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    if (pixel_index(gid, groups) >= p[0]) {
        return;
    }
    var above = 0u;
    var head = 255u;
    for (; head > 0u; head--) {
        let n = atomicLoad(&words[p[1] + head]);
        if (above + n >= p[3]) {
            break;
        }
        above += n;
    }
    var bucket = head * 256u + 255u;
    for (; bucket > head * 256u; bucket--) {
        let n = atomicLoad(&words[p[2] + bucket]);
        if (above + n >= p[3]) {
            break;
        }
        above += n;
    }
    atomicStore(&words[0], bucket);
}

// Every pixel at or above the cut's bucket, counted and, while the list
// holds, listed with its colour's bits, in whatever order the threads come.
// p: [n, T, cap].
@compute @workgroup_size(256)
fn light_list(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let i = pixel_index(gid, groups);
    if (i >= p[0]) {
        return;
    }
    let key = light_key(bitcast<u32>(planes[p[1] + i]));
    if ((key >> 16u) < atomicLoad(&words[0])) {
        return;
    }
    let place = atomicAdd(&words[1], 1u);
    if (place >= p[2]) {
        return;
    }
    let at = 2u + 5u * place;
    atomicStore(&words[at], i);
    atomicStore(&words[at + 1u], key);
    for (var c = 0u; c < 3u; c++) {
        atomicStore(&words[at + 2u + c], bitcast<u32>(px[3u * i + c]));
    }
}

// ── The fixed-point sums ─────────────────────────────────────────────────────

fn i96_neg(a: vec3<u32>) -> vec3<u32> {
    return i96_add(~a, vec3<u32>(1u, 0u, 0u));
}

fn i96_sub(a: vec3<u32>, b: vec3<u32>) -> vec3<u32> {
    return i96_add(a, i96_neg(b));
}

// `a << n`, `n` in 0..96.
fn u96_shl(a: vec3<u32>, n: u32) -> vec3<u32> {
    if (n == 0u) {
        return a;
    }
    if (n >= 64u) {
        return vec3<u32>(0u, 0u, a.x << (n - 64u));
    }
    if (n >= 32u) {
        let k = n - 32u;
        if (k == 0u) {
            return vec3<u32>(0u, a.x, a.y);
        }
        return vec3<u32>(0u, a.x << k, (a.y << k) | (a.x >> (32u - k)));
    }
    return vec3<u32>(a.x << n, (a.y << n) | (a.x >> (32u - n)), (a.z << n) | (a.y >> (32u - n)));
}

// `a >> n` (logical), `n` in 0..96.
fn u96_shr(a: vec3<u32>, n: u32) -> vec3<u32> {
    if (n == 0u) {
        return a;
    }
    if (n >= 64u) {
        return vec3<u32>(a.z >> (n - 64u), 0u, 0u);
    }
    if (n >= 32u) {
        let k = n - 32u;
        if (k == 0u) {
            return vec3<u32>(a.y, a.z, 0u);
        }
        return vec3<u32>((a.y >> k) | (a.z << (32u - k)), a.z >> k, 0u);
    }
    return vec3<u32>((a.x >> n) | (a.y << (32u - n)), (a.y >> n) | (a.z << (32u - n)), a.z >> n);
}

// Leading zeros of a non-zero `a`.
fn u96_clz(a: vec3<u32>) -> u32 {
    if (a.z != 0u) {
        return countLeadingZeros(a.z);
    }
    if (a.y != 0u) {
        return 32u + countLeadingZeros(a.y);
    }
    return 64u + countLeadingZeros(a.x);
}

// `detail::box_fixed`: `v` on the 2^48 grid, rounded half away from zero,
// clamped to ±2^28 (±2^76); NaN is 0. From the float's bits alone.
fn box_fixed(v: f32) -> vec3<u32> {
    let bits = bitcast<u32>(v);
    let e = (bits >> 23u) & 0xffu;
    let frac = bits & 0x7fffffu;
    var mag = vec3<u32>(0u, 0u, 0u);
    if (e == 0xffu && frac != 0u) {
        return mag;
    }
    if ((bits & 0x7fffffffu) > 0x4d800000u) {
        // Past 2^28 (or infinite): 2^76.
        mag = vec3<u32>(0u, 0u, 0x1000u);
    } else {
        var m = frac;
        var ee = e;
        if (e != 0u) {
            m = m | 0x800000u;
        } else {
            ee = 1u;
        }
        // v · 2^48 = m · 2^(ee − 102).
        if (ee >= 102u) {
            mag = u96_shl(vec3<u32>(m, 0u, 0u), ee - 102u);
        } else {
            let k = 102u - ee;
            if (k < 32u) {
                mag = vec3<u32>((m + (1u << (k - 1u))) >> k, 0u, 0u);
            }
        }
    }
    if ((bits >> 31u) == 1u) {
        return i96_neg(mag);
    }
    return mag;
}

// `n / d` for `d` in 1..65536: the quotient and the remainder, by 16-bit
// digits (each partial `rem · 2^16 + digit` stays below 2^32).
fn u96_div16(n: vec3<u32>, d: u32) -> vec4<u32> {
    var q = vec3<u32>(0u, 0u, 0u);
    var rem = 0u;
    for (var i = 0u; i < 6u; i++) {
        let limb = 2u - i / 2u;
        let shift = select(0u, 16u, i % 2u == 0u);
        let digit = (n[limb] >> shift) & 0xffffu;
        let cur = (rem << 16u) | digit;
        let qd = cur / d;
        rem = cur - qd * d;
        q[limb] = q[limb] | (qd << shift);
    }
    return vec4<u32>(q, rem);
}

// The f32 nearest `sum / (a · b · 2^48)` (ties to even), `sum` signed, `a`
// and `b` in 1..65536: `box_mean`'s mean of a window of `a · b` samples.
fn fixed_mean(sum: vec3<u32>, a: u32, b: u32) -> f32 {
    let neg = (sum.z >> 31u) == 1u;
    var m = sum;
    if (neg) {
        m = i96_neg(sum);
    }
    if (all(m == vec3<u32>(0u, 0u, 0u))) {
        return 0.0;
    }
    // The leading bit to 95, so the quotient keeps at least 64 bits.
    let sh = u96_clz(m);
    m = u96_shl(m, sh);
    let qa = u96_div16(m, a);
    let qb = u96_div16(qa.xyz, b);
    let q = qb.xyz;
    let sticky_rem = qa.w != 0u || qb.w != 0u;
    let lead = 95u - u96_clz(q);
    // The top 24 bits, the round bit below them, and whether anything is
    // left below that.
    var mant = u96_shr(q, lead - 23u).x;
    let round = (u96_shr(q, lead - 24u).x & 1u) == 1u;
    let below = !all(u96_shl(q, 96u - (lead - 24u)) == vec3<u32>(0u, 0u, 0u));
    var exp = lead;
    if (round && (below || sticky_rem || (mant & 1u) == 1u)) {
        mant = mant + 1u;
        if (mant == 0x1000000u) {
            mant = 0x800000u;
            exp = exp + 1u;
        }
    }
    // q · 2^−(48 + sh) has its leading bit at 2^(exp − 48 − sh).
    let biased = exp + 127u - 48u - sh;
    let out = (biased << 23u) | (mant & 0x7fffffu) | select(0u, 0x80000000u, neg);
    return bitcast<f32>(out);
}

// ── The kernels ──────────────────────────────────────────────────────────────
//
// Each a step of `detail::dehaze_held` past its light, over the render's
// rectangle (`n` pixels, `w` wide). Planes (binding 6) at the offsets in
// each step's words: T the transmission, L the luminance (later a channel's
// plane), S a scratch plane, and the fast guided filter's coarse planes.

// `box_line` down every column of one or more planes: one thread takes a run
// of samples of a column, adds its first window's taps in the exact 96-bit
// sums, then slides (the entering tap added, the leaving one dropped) and
// divides each window's sum. The same sums and the same division as one
// running sum, so the same means, bit for bit. A run is at least a window
// long, so a sample costs O(1), and neighbouring threads are neighbouring
// columns. Windows are clipped to the line; the taps past its start (bit 0) or
// end (bit 1) of `zeros` count as zeros. The planes stand one after another
// from `src` and from `dst`, each of len × lines samples, and share the
// dispatch.
// p: [planes · lines · runs, src, dst, len, lines, line_step, along, r, zeros,
// run].
@compute @workgroup_size(256)
fn box_runs(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let t = pixel_index(gid, groups);
    if (t >= p[0]) {
        return;
    }
    let len = p[3];
    let lines = p[4];
    let runs = lines * ((len + p[9] - 1u) / p[9]);
    let u = t % runs;
    let base = (t / runs) * len * lines + (u % lines) * p[5];
    let along = p[6];
    let src = p[1] + base;
    let dst = p[2] + base;
    let r = p[7];
    let first = (u / lines) * p[9];
    let end = min(first + p[9], len);
    var sum = vec3<u32>(0u, 0u, 0u);
    let lo = select(0u, first - r, first >= r);
    let hi = min(first + r, len - 1u);
    for (var i = lo; i <= hi; i++) {
        sum = i96_add(sum, box_fixed(planes[src + i * along]));
    }
    for (var i = first; i < end; i++) {
        if (i > first) {
            // [i - 1 - r, i - 1 + r] becomes [i - r, i + r].
            if (i + r < len) {
                sum = i96_add(sum, box_fixed(planes[src + (i + r) * along]));
            }
            if (i > r) {
                sum = i96_sub(sum, box_fixed(planes[src + (i - r - 1u) * along]));
            }
        }
        planes[dst + i * along] = fixed_mean(sum, box_taps(i), 1u);
    }
}

// The taps sample `i` of a line divides by, from `box_runs`' words.
fn box_taps(i: u32) -> u32 {
    let len = p[3];
    let r = p[7];
    var taps = min(i + r, len - 1u) - select(0u, i - r, i >= r) + 1u;
    if ((p[8] & 1u) == 1u && i < r) {
        taps += r - i;
    }
    if ((p[8] & 2u) == 2u && i + r > len - 1u) {
        taps += i + r - (len - 1u);
    }
    return taps;
}

// `box_runs` along the rows, with its words (`along` 1, `run` a multiple of
// 256, p[0] 256 × planes × rows × runs): the same sums and divisions, but a
// group takes one run of one row and sums 256 samples at a time by prefix,
// so its threads read neighbours and not 256 rows (`feather.wgsl`'s
// `pass_x` does the same, and says what else was weighed).
@compute @workgroup_size(256)
fn box_rows(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(num_workgroups) groups: vec3<u32>,
    @builtin(local_invocation_index) j: u32,
) {
    let g = wg.x + wg.y * groups.x;
    if (g >= p[0] / 256u) {
        return;
    }
    let len = p[3];
    let lines = p[4];
    let runs = lines * ((len + p[9] - 1u) / p[9]);
    let u = g % runs;
    let base = (g / runs) * len * lines + (u % lines) * p[5];
    let src = p[1] + base;
    let dst = p[2] + base;
    let r = p[7];
    let first = (u / lines) * p[9];
    let end = min(first + p[9], len);
    // The run's first window, its taps split among the group.
    let lo = select(0u, first - r, first >= r);
    let hi = min(first + r, len - 1u);
    var opening = vec3<u32>(0u, 0u, 0u);
    for (var i = lo + j; i <= hi; i += 256u) {
        opening = i96_add(opening, box_fixed(planes[src + i]));
    }
    stretch[j] = opening;
    prefix_stretch(j);
    var sum = stretch[255];
    workgroupBarrier();
    // `sum` is the window of the sample before the stretch (the run's first
    // window at its start); each sample adds the step from its neighbour's.
    for (var at = first; at < end; at += 256u) {
        let i = at + j;
        var delta = vec3<u32>(0u, 0u, 0u);
        if (i > first && i < end) {
            if (i + r < len) {
                delta = box_fixed(planes[src + i + r]);
            }
            if (i > r) {
                delta = i96_sub(delta, box_fixed(planes[src + i - r - 1u]));
            }
        }
        stretch[j] = delta;
        prefix_stretch(j);
        if (i < end) {
            planes[dst + i] = fixed_mean(i96_add(sum, stretch[j]), box_taps(i), 1u);
        }
        sum = i96_add(sum, stretch[255]);
        workgroupBarrier();
    }
}

// The raw transmission's dark channel: each pixel's smallest channel over
// the light's luminance. p: [n, T, 1 / Y_A].
fn dehaze_dark(i: u32) {
    let c = pixel;
    planes[p[op_at + 1u] + i] = min(min(c.x, c.y), c.z) * word(op_at + 2u);
}

// `detail::min_filter`, one axis, by van Herk and Gil–Werman's blocks of
// `k = 2r + 1` (Pass 116e2b): `min_blocks`, one thread a block of a line,
// writes each sample's minimum from its block's start (`g`) and to its
// block's end (`h`, the end held to the line's); `min_out`, one thread a
// sample, takes its clipped window's minimum from them. A window of `k`
// spans at most two blocks: one, from its start, is `g` at its end; two
// are `h` at its start with `g` at its end. A window the line clips is
// shorter, inside one block, and starts at the block's start (the line's
// first) or ends at its end (the line's last). Minima by key (`exact_min`)
// are exact in any order, so the CPU's, bit for bit (but for which zero).
// Neighbouring threads lie along a row in both directions (`along` 1: along
// one line; else across the columns), so a group reads memory that lies
// together and not 256 rows.
// p: [lines · blocks, src, g, h, len, lines, line_step, along, k].
@compute @workgroup_size(256)
fn min_blocks(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let t = pixel_index(gid, groups);
    if (t >= p[0]) {
        return;
    }
    let len = p[4];
    let lines = p[5];
    let k = p[8];
    let along = p[7];
    let blocks = (len + k - 1u) / k;
    let b = select(t / lines, t % blocks, along == 1u);
    let base = select(t % lines, t / blocks, along == 1u) * p[6];
    let first = b * k;
    let last = min(first + k, len) - 1u;
    var m = planes[p[1] + base + first * along];
    planes[p[2] + base + first * along] = m;
    for (var i = first + 1u; i <= last; i++) {
        m = exact_min(m, planes[p[1] + base + i * along]);
        planes[p[2] + base + i * along] = m;
    }
    m = planes[p[1] + base + last * along];
    planes[p[3] + base + last * along] = m;
    for (var i = last; i > first; i--) {
        m = exact_min(m, planes[p[1] + base + (i - 1u) * along]);
        planes[p[3] + base + (i - 1u) * along] = m;
    }
}

// p: [lines · len, g, h, dst, len, lines, line_step, along, r, k].
@compute @workgroup_size(256)
fn min_out(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let t = pixel_index(gid, groups);
    if (t >= p[0]) {
        return;
    }
    let len = p[4];
    let lines = p[5];
    let r = p[8];
    let k = p[9];
    let along = p[7];
    let i = select(t / lines, t % len, along == 1u);
    let base = select(t % lines, t / len, along == 1u) * p[6];
    let a = select(0u, i - r, i >= r);
    let b = min(i + r, len - 1u);
    var m: f32;
    if (a / k != b / k) {
        m = exact_min(planes[p[2] + base + a * along], planes[p[1] + base + b * along]);
    } else if (a % k == 0u) {
        m = planes[p[1] + base + b * along];
    } else {
        m = planes[p[2] + base + a * along];
    }
    planes[p[3] + base + i * along] = m;
}

// `t̃ = 1 − ω · dark`. p: [n, T, ω].
@compute @workgroup_size(256)
fn dehaze_t(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let i = pixel_index(gid, groups);
    if (i >= p[0]) {
        return;
    }
    planes[p[1] + i] = 1.0 - word(2u) * planes[p[1] + i];
}

// The guide: the stage's luminance. p: [n, L, luma (3)].
fn dehaze_luma(i: u32) {
    planes[p[op_at + 1u] + i] = luma(pixel, op_at + 2u);
}

// `fast_guided`'s cell means of the guide and of t̃, each cell on frame
// multiples of `s`, over the pixels of it the rectangle holds: an exact sum
// divided once. p: [cells, lw, cx0, cy0, fx, fy, w, h, s, L, T, low_i, low_p].
@compute @workgroup_size(256)
fn cell_means(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let c = pixel_index(gid, groups);
    if (c >= p[0]) {
        return;
    }
    let lw = p[1];
    let ci = p[2] + c % lw;
    let cj = p[3] + c / lw;
    let fx = p[4];
    let fy = p[5];
    let s = p[8];
    let x0 = max(ci * s, fx) - fx;
    let x1 = min((ci + 1u) * s, fx + p[6]) - fx;
    let y0 = max(cj * s, fy) - fy;
    let y1 = min((cj + 1u) * s, fy + p[7]) - fy;
    var si = vec3<u32>(0u, 0u, 0u);
    var sp = vec3<u32>(0u, 0u, 0u);
    for (var y = y0; y < y1; y++) {
        for (var x = x0; x < x1; x++) {
            let k = y * p[6] + x;
            si = i96_add(si, box_fixed(planes[p[9] + k]));
            sp = i96_add(sp, box_fixed(planes[p[10] + k]));
        }
    }
    planes[p[11] + c] = fixed_mean(si, x1 - x0, y1 - y0);
    planes[p[12] + c] = fixed_mean(sp, x1 - x0, y1 - y0);
}

// The coarse products: `I·p` and `I·I`. p: [cells, low_i, low_p, ip, ii].
@compute @workgroup_size(256)
fn coarse_products(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let c = pixel_index(gid, groups);
    if (c >= p[0]) {
        return;
    }
    let i = planes[p[1] + c];
    planes[p[3] + c] = i * planes[p[2] + c];
    planes[p[4] + c] = i * i;
}

// `centred_coefficients`' last step, over the box means: `a` into the
// `mean(I·p)` plane, `b` into the `mean(p)` plane.
// p: [cells, mean_i, mean_p, mean_ip, mean_ii, ε].
@compute @workgroup_size(256)
fn coarse_ab(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let c = pixel_index(gid, groups);
    if (c >= p[0]) {
        return;
    }
    let m = planes[p[1] + c];
    let pm = planes[p[2] + c];
    // Rust's `max(0.0)` takes 0 for a NaN.
    let v = planes[p[4] + c] - m * m;
    let vv = select(0.0, v, v > 0.0);
    let cov = planes[p[3] + c] - m * pm;
    let a = cov / (vv + word(5u));
    planes[p[3] + c] = a;
    planes[p[2] + c] = pm - a * m;
}

// `fast_guided`'s output: `â` and `b̂` bilinear between cell centres (the
// CPU's placement of each column and row, in the words), times the guide,
// into T. p: [n, w, a, b, lw, L, T, xs, ys], then at `xs` and `ys` each
// column's and row's `(i0, i1, t)`.
@compute @workgroup_size(256)
fn guided_up(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let i = pixel_index(gid, groups);
    if (i >= p[0]) {
        return;
    }
    let w = p[1];
    let lw = p[4];
    let x = i % w;
    let y = i / w;
    let xo = p[7] + 3u * x;
    let yo = p[8] + 3u * y;
    let i0 = p[xo];
    let i1 = p[xo + 1u];
    let tx = word(xo + 2u);
    let r0 = p[yo] * lw;
    let r1 = p[yo + 1u] * lw;
    let ty = word(yo + 2u);
    let a = p[2];
    let b = p[3];
    let at = planes[a + r0 + i0] + tx * (planes[a + r0 + i1] - planes[a + r0 + i0]);
    let ab = planes[a + r1 + i0] + tx * (planes[a + r1 + i1] - planes[a + r1 + i0]);
    let bt = planes[b + r0 + i0] + tx * (planes[b + r0 + i1] - planes[b + r0 + i0]);
    let bb = planes[b + r1 + i0] + tx * (planes[b + r1 + i1] - planes[b + r1 + i0]);
    let la = at + ty * (ab - at);
    let lb = bt + ty * (bb - bt);
    planes[p[6] + i] = la * planes[p[5] + i] + lb;
}

// One channel of the working buffer into a plane. p: [n, C, channel].
fn channel_plane(i: u32) {
    planes[p[op_at + 1u] + i] = pixel[p[op_at + 2u]];
}

// `detail::toe_above`.
fn toe_above(x: f32, lo: f32, knee: f32) -> f32 {
    let d = x - lo;
    if (d >= knee) {
        return x;
    }
    return lo + knee * exp((d - knee) / knee);
}

// `detail::dehaze_hold`.
fn dehaze_hold(j: f32, i: f32, knee: f32) -> f32 {
    let lo = min(i, 0.0);
    let hi = max(i, 1.0);
    let held = toe_above(j, lo, knee);
    return hi - toe_above(hi - held, 0.0, knee);
}

// The recovery of one channel about its local mean, held in its input's
// range, blended by the amount. p: [n, T, C (the channel's box mean),
// channel, amount, t0, knee].
fn dehaze_recover(i: u32) {
    let k = p[op_at + 3u];
    let tt = clamp(planes[p[op_at + 1u] + i], word(op_at + 5u), 1.0);
    let v = pixel[k];
    let m = planes[p[op_at + 2u] + i];
    let j = dehaze_hold((v - m) / tt + m, v, word(op_at + 6u));
    pixel[k] = v + word(op_at + 4u) * (j - v);
}

// A negative amount: the veil, in the light's colour. p: [n, t', veil (3)].
fn dehaze_veil(i: u32) {
    let c = pixel;
    let t = word(op_at + 1u);
    pixel = vec3<f32>(c.x * t + word(op_at + 2u), c.y * t + word(op_at + 3u), c.z * t + word(op_at + 4u));
}
