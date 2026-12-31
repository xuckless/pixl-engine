
// Tone's local Laplacian base on the device (Pass 118b): `laplacian::base`
// transcribed into f32, one kernel per loop, on planes in `planes` at the
// offsets a step's words give (src/gpu/laplacian.rs lays them out). Every
// sum runs over its taps in the CPU's order and divides by the weights of the
// taps the buffer has, as the CPU's does; nothing here relies on exact float
// ordering (item 83), and the level a coefficient takes is continuous across
// a level's edge, so an ulp apart never flips a result.

var<private> LL_TAPS: array<f32, 5> = array<f32, 5>(1.0, 4.0, 6.0, 4.0, 1.0);

fn ll_signed(i: u32) -> i32 {
    return bitcast<i32>(p[i]);
}

// ⌊a / 2⌋ for any sign (Rust's `div_euclid(2)`).
fn ll_half_floor(a: i32) -> i32 {
    return (a - select(0, 1, a < 0)) / 2;
}

// A float's bits, ordered as the float: larger float, larger word.
fn ll_ordered(v: f32) -> u32 {
    let b = bitcast<u32>(v);
    return select(b | 0x80000000u, ~b, (b & 0x80000000u) != 0u);
}

// The stage's luma of each pixel into a plane. Words: n, luma (3), dst.
fn ll_luma(i: u32) {
    planes[p[op_at + 4u] + i] = luma(pixel, op_at + 1u);
}

// The plane's range into counters 3 (the largest ~ordered: the least) and 4
// (the largest ordered), which a render zeroes first. Words: n, src.
fn ll_range(i: u32) {
    let o = ll_ordered(planes[p[op_at + 1u] + i]);
    atomicMax(&bad[tally + 3u], ~o);
    atomicMax(&bad[tally + 4u], o);
}

// A value over a run of `planes`. Words: n, dst, value.
@compute @workgroup_size(256)
fn ll_fill(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let i = pixel_index(gid, groups);
    if (i >= p[0]) {
        return;
    }
    planes[p[1] + i] = word(2u);
}

// The remap at level γ: `v − d·exp(−d²·inv)`, `d = v − γ`. Words: n, src,
// dst, γ, inv (`1 / 2σ²`).
@compute @workgroup_size(256)
fn ll_remap(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let i = pixel_index(gid, groups);
    if (i >= p[0]) {
        return;
    }
    let v = planes[p[1] + i];
    let d = v - word(3u);
    planes[p[2] + i] = v - d * exp(-(d * d) * word(4u));
}

// REDUCE across: level k's rows onto level k + 1's columns. Words: n (dst_w ×
// src_h), src, dst, src_w, dst_w, c0 (`2·gd.x0 − gs.x0`).
@compute @workgroup_size(256)
fn ll_reduce_x(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let i = pixel_index(gid, groups);
    if (i >= p[0]) {
        return;
    }
    let src_w = i32(p[3]);
    let r = i / p[4];
    let c = ll_signed(5u) + 2 * i32(i % p[4]);
    let row = p[1] + r * p[3];
    var sum = 0.0;
    var norm = 0.0;
    for (var t = 0; t < 5; t++) {
        let x = c + t - 2;
        if (x >= 0 && x < src_w) {
            sum += LL_TAPS[t] * planes[row + u32(x)];
            norm += LL_TAPS[t];
        }
    }
    planes[p[2] + i] = sum / norm;
}

// REDUCE down: the across pass's rows onto level k + 1's rows. Words: n
// (w × dst_h), src, dst, w, src_h, c0 (`2·gd.y0 − gs.y0`).
@compute @workgroup_size(256)
fn ll_reduce_y(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let i = pixel_index(gid, groups);
    if (i >= p[0]) {
        return;
    }
    let src_h = i32(p[4]);
    let x = i % p[3];
    let c = ll_signed(5u) + 2 * i32(i / p[3]);
    var sum = 0.0;
    var norm = 0.0;
    for (var t = 0; t < 5; t++) {
        let y = c + t - 2;
        if (y >= 0 && y < src_h) {
            sum += LL_TAPS[t] * planes[p[1] + u32(y) * p[3] + x];
            norm += LL_TAPS[t];
        }
    }
    planes[p[2] + i] = sum / norm;
}

// EXPAND across: level k + 1's columns onto level k's lattice, the coarse
// samples `J` with `|i − 2J| ≤ 2` ascending. Words: n (dst_w × src_h), src,
// dst, src_w, dst_w, fx0 (`gf.x0`), cx0 (`gc.x0`).
@compute @workgroup_size(256)
fn ll_expand_x(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let i = pixel_index(gid, groups);
    if (i >= p[0]) {
        return;
    }
    let src_w = i32(p[3]);
    let r = i / p[4];
    let fi = ll_signed(5u) + i32(i % p[4]);
    let row = p[1] + r * p[3];
    var sum = 0.0;
    var norm = 0.0;
    for (var j = ll_half_floor(fi - 2); j <= ll_half_floor(fi + 2); j++) {
        let d = fi - 2 * j;
        let k = j - ll_signed(6u);
        if (d >= -2 && d <= 2 && k >= 0 && k < src_w) {
            sum += LL_TAPS[d + 2] * planes[row + u32(k)];
            norm += LL_TAPS[d + 2];
        }
    }
    planes[p[2] + i] = sum / norm;
}

// EXPAND down onto level k's lattice, then (mode 0) the coefficient at level
// j: `L = R_k − e` taken with weight `1 − a` where `⌊G_k / s⌋ = j` and `a`
// where it is `j − 1`, added into `dst`; or (mode 1, the collapse) `e` added
// to `dst`'s coefficient. Words: n (w × dst_h), src, dst, w, src_h, fy0, cy0,
// mode, R_k, G_k, spacing, j.
@compute @workgroup_size(256)
fn ll_expand_y(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let i = pixel_index(gid, groups);
    if (i >= p[0]) {
        return;
    }
    let src_h = i32(p[4]);
    let x = i % p[3];
    let fi = ll_signed(5u) + i32(i / p[3]);
    var sum = 0.0;
    var norm = 0.0;
    for (var j = ll_half_floor(fi - 2); j <= ll_half_floor(fi + 2); j++) {
        let d = fi - 2 * j;
        let k = j - ll_signed(6u);
        if (d >= -2 && d <= 2 && k >= 0 && k < src_h) {
            sum += LL_TAPS[d + 2] * planes[p[1] + u32(k) * p[3] + x];
            norm += LL_TAPS[d + 2];
        }
    }
    let e = sum / norm;
    let o = p[2] + i;
    if (p[7] == 1u) {
        planes[o] = e + planes[o];
        return;
    }
    let lap = planes[p[8] + i] - e;
    let t = planes[p[9] + i] / word(10u);
    let f = floor(t);
    let jp = i32(f);
    let level = ll_signed(11u);
    if (jp == level) {
        planes[o] = planes[o] + (1.0 - (t - f)) * lap;
    } else if (jp == level - 1) {
        planes[o] = planes[o] + (t - f) * lap;
    }
}
