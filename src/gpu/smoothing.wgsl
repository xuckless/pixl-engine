// Adjustment smoothing (`smoothing.rs`): the change an op made, as a gain in
// stops and a remainder a channel, filtered by the fast guided filter
// (`dehaze.wgsl`'s) and put back on the op's input. Its counters are, from
// the one its words name: at the floor, moved, signed, near zero, held.

struct Change {
    // The guide: the input's luminance in stops.
    shown: f32,
    ell: f32,
    rest: vec3<f32>,
}

const SITE_KEPT: u32 = 1u;
const SITE_TRANSFER: u32 = 2u;

fn count_smoothing(at: u32, k: u32) {
    atomicAdd(&bad[tally + at + k], 1u);
}

// `smoothing::field` at one pixel: `a` the op's input, `b` its output, the
// stage's weights at `luma_at`.
fn change_of(a: vec3<f32>, b: vec3<f32>, site: u32, luma_at: u32, counters: u32) -> Change {
    let negative = min3(a) < 0.0;
    if (negative) {
        count_smoothing(counters, 2u);
    }
    var ya = luma(a, luma_at);
    var yb = luma(b, luma_at);
    if (negative) {
        ya = luma(abs(a), luma_at);
        yb = luma(abs(b), luma_at);
        if (site != SITE_TRANSFER) {
            return Change(log2(max(ya, SMOOTH_GUIDE_FLOOR)), 0.0, b - a);
        }
    }
    if (site != SITE_KEPT) {
        let near = (!negative && min3(b) < 0.0)
            || !(ya >= SMOOTH_GUIDE_FLOOR && yb >= SMOOTH_GUIDE_FLOOR)
            || abs(log2(yb / ya)) > SMOOTH_NEAR_STOPS;
        if (near) {
            count_smoothing(counters, 3u);
            return Change(log2(max(ya, SMOOTH_GUIDE_FLOOR)), 0.0, b - a);
        }
    }
    let l = log2(max(yb, SMOOTH_FLOOR) / max(ya, SMOOTH_FLOOR));
    if (!(ya >= SMOOTH_FLOOR && yb >= SMOOTH_FLOOR) || abs(l) > SMOOTH_ELL_MAX) {
        count_smoothing(counters, 0u);
    }
    let ell = clamp(l, -SMOOTH_ELL_MAX, SMOOTH_ELL_MAX);
    return Change(log2(max(ya, SMOOTH_GUIDE_FLOOR)), ell, b - a * exp2(ell));
}

fn planes3(at: u32, i: u32, n: u32) -> vec3<f32> {
    return vec3<f32>(planes[at + i], planes[at + n + i], planes[at + 2u * n + i]);
}

// `smoothing::reapply` at one pixel, counting one it moves.
fn reapplied(input: vec3<f32>, ell: f32, rest: vec3<f32>, counters: u32) {
    let out = input * exp2(clamp(ell, -SMOOTH_ELL_MAX, SMOOTH_ELL_MAX)) + rest;
    if (max3(abs(out - pixel)) > SMOOTH_MOVED) {
        count_smoothing(counters, 1u);
    }
    pixel = out;
}

// The luma a pixel's chroma is taken about: its magnitudes' where a channel is
// below 0. p: [n, dst, luma (3)].
fn signed_luma(i: u32) {
    let c = select(pixel, abs(pixel), min3(pixel) < 0.0);
    planes[p[op_at + 1u] + i] = luma(c, op_at + 2u);
}

// The change into planes: the guide, the gain, the remainder's three.
// p: [n, input (3 planes), guide, gain, remainder, site, counters, luma (3)].
fn smooth_field(i: u32) {
    let n = p[op_at];
    let c = change_of(planes3(p[op_at + 1u], i, n), pixel, p[op_at + 5u], op_at + 7u, p[op_at + 6u]);
    planes[p[op_at + 2u] + i] = c.shown;
    planes[p[op_at + 3u] + i] = c.ell;
    for (var k = 0u; k < 3u; k++) {
        planes[p[op_at + 4u] + k * n + i] = c.rest[k];
    }
}

// Each cell's least and greatest gain over the pixels of it the rectangle
// holds. p: [cells, across, cx0, cy0, fx, fy, w, h, s, gain, lo, hi].
@compute @workgroup_size(256)
fn cell_range(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let c = pixel_index(gid, groups);
    if (c >= p[0]) {
        return;
    }
    let ci = p[2] + c % p[1];
    let cj = p[3] + c / p[1];
    let s = p[8];
    let x0 = max(ci * s, p[4]) - p[4];
    let x1 = min((ci + 1u) * s, p[4] + p[6]) - p[4];
    let y0 = max(cj * s, p[5]) - p[5];
    let y1 = min((cj + 1u) * s, p[5] + p[7]) - p[5];
    var lo = planes[p[9] + y0 * p[6] + x0];
    var hi = lo;
    for (var y = y0; y < y1; y++) {
        for (var x = x0; x < x1; x++) {
            let v = planes[p[9] + y * p[6] + x];
            lo = min(lo, v);
            hi = max(hi, v);
        }
    }
    planes[p[10] + c] = lo;
    planes[p[11] + c] = hi;
}

// The ranges over `reach` cells either side, along a row or a column.
// p: [cells, lo, hi, dst lo, dst hi, across, down the grid, down, reach].
@compute @workgroup_size(256)
fn span_range(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let c = pixel_index(gid, groups);
    if (c >= p[0]) {
        return;
    }
    let along = select(1u, p[5], p[7] == 1u);
    let len = select(p[5], p[6], p[7] == 1u);
    let k = select(c % p[5], c / p[5], p[7] == 1u);
    let base = c - k * along;
    var lo = planes[p[1] + c];
    var hi = planes[p[2] + c];
    for (var j = select(0u, k - p[8], k >= p[8]); j < min(k + p[8] + 1u, len); j++) {
        lo = min(lo, planes[p[1] + base + j * along]);
        hi = max(hi, planes[p[2] + base + j * along]);
    }
    planes[p[3] + c] = lo;
    planes[p[4] + c] = hi;
}

// The filtered change on the op's input: the gain held inside its cell's
// range (`hold` 1), and Dehaze's (`dehaze` 1) inside the input's own.
// p: [n, input, gain, remainder, hold, lo, hi, w, fx, fy, s, cx0, cy0, across,
// dehaze, knee, counters].
fn smooth_apply(i: u32) {
    let n = p[op_at];
    var ell = planes[p[op_at + 2u] + i];
    if (p[op_at + 4u] == 1u) {
        let w = p[op_at + 7u];
        let s = p[op_at + 10u];
        let c = ((p[op_at + 9u] + i / w) / s - p[op_at + 12u]) * p[op_at + 13u] + (p[op_at + 8u] + i % w) / s - p[op_at + 11u];
        let held = min(max(ell, planes[p[op_at + 5u] + c]), planes[p[op_at + 6u] + c]);
        if (held != ell) {
            count_smoothing(p[op_at + 16u], 4u);
        }
        ell = held;
    }
    let input = planes3(p[op_at + 1u], i, n);
    reapplied(input, ell, planes3(p[op_at + 3u], i, n), p[op_at + 16u]);
    if (p[op_at + 14u] == 1u) {
        let knee = word(op_at + 15u);
        pixel = vec3<f32>(dehaze_hold(pixel.x, input.x, knee), dehaze_hold(pixel.y, input.y, knee), dehaze_hold(pixel.z, input.z, knee));
    }
}

// `smoothing::transfer`: the change the op made to the smoothed copy, on the
// input as it is. p: [n, copy, input, counters, luma (3)].
fn smooth_transfer(i: u32) {
    let n = p[op_at];
    let c = change_of(planes3(p[op_at + 1u], i, n), pixel, SITE_TRANSFER, op_at + 4u, p[op_at + 3u]);
    reapplied(planes3(p[op_at + 2u], i, n), c.ell, c.rest, p[op_at + 3u]);
}
