// `mask_raster::feather`'s three box passes each way, in its own fixed point
// (`to_fixed`, `divide`, `from_fixed`), each by running sums, O(1) a sample
// whatever the radius. The sums are exact integers, so the two ways of
// walking a line give the same words.
//
// Down a column (`pass_y`), one thread takes a run of `feather_run()`
// consecutive samples of a line, adds its first window's taps, then slides
// (the entering tap added, the leaving one dropped). Thread t takes line
// t % lines, so neighbouring threads are neighbouring columns and read one
// row's neighbours.
//
// Along a row (`pass_x`) that walk would put 256 rows under a group, a line
// of cache each, so a group takes one run of one row instead (`run` a
// multiple of 256) and sums 256 samples at a time by prefix: each thread
// reads the taps entering and leaving its own sample, neighbours in memory,
// and `prefix_stretch` adds them up. Rearranging the rows and runs among
// the threads instead would leave each thread a run of its own, 64 samples
// or more from the next, so still a line of cache a thread; reading a run
// and its reach into workgroup memory would not fit every radius.
//
// The input is put on the grid once, as the first pass reads it. Between
// passes the i32 words lie bitcast in the f32 buffers (the scratch, then the
// output) and are only ever bitcast back, never read as a float. The sums are
// 64 bits in two u32 (low, high), so exact, and a sum is a function of its
// taps alone. Only the last pass writes floats, snapping below 1e-6 to 0 and
// above 1 to 1. Taps past a side whose rule is Extend are left out of the
// count (`tap_count`; `extend(0..4)` is left, right, top, bottom, 1 for
// Extend). The packer keeps the count below 2^16.

// `to_fixed`: `v · 2^28` rounded half away from zero, saturated to i32; NaN
// is 0. From the float's bits alone.
fn fixed_of(bits: u32) -> u32 {
    let size = bits & 0x7fffffffu;
    if (size > 0x7f800000u) {
        return 0u;
    }
    let neg = (bits >> 31u) == 1u;
    // |v| >= 8 is past i32.
    if (size >= 0x41000000u) {
        return select(0x7fffffffu, 0x80000000u, neg);
    }
    let e = size >> 23u;
    let m = select(bits & 0x7fffffu, (bits & 0x7fffffu) | 0x800000u, e != 0u);
    // v · 2^28 = m · 2^(e − 122).
    var mag = 0u;
    if (e >= 122u) {
        mag = m << (e - 122u);
    } else if (122u - e < 32u) {
        let k = 122u - e;
        mag = (m + (1u << (k - 1u))) >> k;
    }
    return select(mag, 0u - mag, neg);
}

// `from_fixed`: the f32 nearest `v / 2^28` (ties to even), assembled in
// integers (WGSL leaves an i32's conversion's rounding open).
fn float_of(v: u32) -> f32 {
    let neg = (v >> 31u) == 1u;
    let mag = select(v, 0u - v, neg);
    if (mag == 0u) {
        return 0.0;
    }
    var lead = 31u - countLeadingZeros(mag);
    var mant = 0u;
    if (lead <= 23u) {
        mant = mag << (23u - lead);
    } else {
        let k = lead - 23u;
        mant = mag >> k;
        let left = mag & ((1u << k) - 1u);
        let tie = 1u << (k - 1u);
        if (left > tie || (left == tie && (mant & 1u) == 1u)) {
            mant += 1u;
            if (mant == 0x1000000u) {
                mant = 0x800000u;
                lead += 1u;
            }
        }
    }
    return bitcast<f32>(((lead + 99u) << 23u) | (mant & 0x7fffffu) | (v & 0x80000000u));
}

// Whether the CPU's mean of the exact tie `k + ½` over `n` taps (`k >= 1`,
// `n` even) lands below it. `divide` rounds `fl(sum · fl(1 / n))`. With
// `c = ceil(log2 n)` and `rem = 2^(52 + c) mod n`, `fl(1 / n)` is
// `(1 / n)(1 − rem / 2^(52 + c))` when `rem < n / 2`, and above `1 / n`
// otherwise. The product is then short of `k + ½` by more than half an ulp,
// so rounds one ulp down, exactly when `X · rem > 2^(c − 1)`, `X` in [1, 2)
// the tie's significand; adding ½ to that stays below `k + 1`.
fn tie_falls(k: u32, n: u32) -> bool {
    if ((n & (n - 1u)) == 0u) {
        return false;
    }
    let c = 32u - countLeadingZeros(n - 1u);
    var rem = 1u;
    for (var i = 0u; i < 52u + c; i++) {
        rem = (rem << 1u) % n;
    }
    if (2u * rem > n) {
        return false;
    }
    let odd = 2u * k + 1u;
    // X · 2^31 · rem against 2^(c + 30).
    let product = mul_wide(odd << countLeadingZeros(odd), rem);
    let bar = 1u << (c - 2u);
    return product.y > bar || (product.y == bar && product.x != 0u);
}

// `divide(sum, 1 / n)` for `n` in 1..65536 and `|sum| <= n · 2^31`. It is
// `sum / n` rounded half away from zero in integers: a quotient that is no
// tie lies at least `1 / 2n` from the half, far past the f64 product's error,
// so both round it alike; on a tie the CPU's product may fall short
// (`tie_falls`), and this follows it. No case is a step apart.
fn mean_of(sum: vec2<u32>, n: u32) -> u32 {
    let neg = (sum.y >> 31u) == 1u;
    var size = sum;
    if (neg) {
        size = add64(~sum, vec2<u32>(1u, 0u));
    }
    size = add64(size, vec2<u32>(n / 2u, 0u));
    // By 16-bit digits: the high word is at most n / 2.
    let upper = (size.y << 16u) | (size.x >> 16u);
    let q1 = upper / n;
    let lower = ((upper - q1 * n) << 16u) | (size.x & 0xffffu);
    var q = (q1 << 16u) | (lower / n);
    if ((n & 1u) == 0u && lower % n == 0u && q >= 2u && tie_falls(q - 1u, n)) {
        q -= 1u;
    }
    return select(q, 0u - q, neg);
}

// An i32 word as 64 bits.
fn wide(v: u32) -> vec2<u32> {
    return vec2<u32>(v, bitcast<u32>(bitcast<i32>(v) >> 31u));
}

// The word at `k` that pass `axis` reads (0 across, 1 down).
fn tap(axis: u32, k: u32) -> vec2<u32> {
    if (axis == 1u) {
        return wide(bitcast<u32>(tmp[k]));
    }
    if (feather_from_output() == 1u) {
        return wide(bitcast<u32>(dst[k]));
    }
    return wide(fixed_of(src_word(0u, k)));
}

// The taps sample `i` of a line of `len` divides by, in pass `axis`.
fn taps_of(axis: u32, i: u32, len: u32) -> u32 {
    let r = feather_radius();
    var n = 2u * r + 1u;
    if (feather_extend(2u * axis) == 1.0 && i < r) {
        n -= r - i;
    }
    if (feather_extend(2u * axis + 1u) == 1.0 && i + r > len - 1u) {
        n -= i + r - (len - 1u);
    }
    return n;
}

// A group is a run of a row. p[0] is 256 × rows × runs.
@compute @workgroup_size(256)
fn pass_x(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(num_workgroups) groups: vec3<u32>,
    @builtin(local_invocation_index) j: u32,
) {
    let g = wg.x + wg.y * groups.x;
    if (g >= p[0] / 256u) {
        return;
    }
    let d = out_desc();
    let len = d.w;
    let base = (g % d.h) * len;
    let first = (g / d.h) * feather_run();
    let end = min(first + feather_run(), len);
    let r = feather_radius();
    // The run's first window, its taps split among the group.
    let lo = select(0u, first - r, first >= r);
    let hi = min(first + r, len - 1u);
    var opening = vec2<u32>(0u, 0u);
    for (var i = lo + j; i <= hi; i += 256u) {
        opening = add64(opening, tap(0u, base + i));
    }
    stretch[j] = vec3<u32>(opening, 0u);
    prefix_stretch(j);
    var sum = stretch[255].xy;
    workgroupBarrier();
    // `sum` is the window of the sample before the stretch (the run's first
    // window at its start); each sample adds the step from its neighbour's.
    for (var at = first; at < end; at += 256u) {
        let i = at + j;
        var delta = vec2<u32>(0u, 0u);
        if (i > first && i < end) {
            if (i + r < len) {
                delta = tap(0u, base + i + r);
            }
            if (i > r) {
                let gone = tap(0u, base + i - r - 1u);
                delta = add64(delta, add64(~gone, vec2<u32>(1u, 0u)));
            }
        }
        stretch[j] = vec3<u32>(delta, 0u);
        prefix_stretch(j);
        if (i < end) {
            let m = mean_of(add64(sum, stretch[j].xy), taps_of(0u, i, len));
            tmp[base + i] = bitcast<f32>(m);
        }
        sum = add64(sum, stretch[255].xy);
        workgroupBarrier();
    }
}

// A thread is a run of a column.
@compute @workgroup_size(256)
fn pass_y(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let t = thread_index(gid, groups);
    if (t >= p[0]) {
        return;
    }
    let d = out_desc();
    let len = d.h;
    let base = t % d.w;
    let along = d.w;
    let first = (t / d.w) * feather_run();
    let end = min(first + feather_run(), len);
    let r = feather_radius();
    var sum = vec2<u32>(0u, 0u);
    let lo = select(0u, first - r, first >= r);
    let hi = min(first + r, len - 1u);
    for (var i = lo; i <= hi; i++) {
        sum = add64(sum, tap(1u, base + i * along));
    }
    for (var i = first; i < end; i++) {
        if (i > first) {
            // [i - 1 - r, i - 1 + r] becomes [i - r, i + r].
            if (i + r < len) {
                sum = add64(sum, tap(1u, base + (i + r) * along));
            }
            if (i > r) {
                let gone = tap(1u, base + (i - r - 1u) * along);
                sum = add64(sum, add64(~gone, vec2<u32>(1u, 0u)));
            }
        }
        let m = mean_of(sum, taps_of(1u, i, len));
        let k = base + i * along;
        if (feather_last() == 1u) {
            let v = float_of(m);
            if (v < 1e-6) {
                dst[k] = 0.0;
            } else {
                dst[k] = min(v, 1.0);
            }
        } else {
            dst[k] = bitcast<f32>(m);
        }
    }
}
