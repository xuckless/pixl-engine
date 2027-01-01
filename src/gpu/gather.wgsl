// `warp::PointSampler` at one map's point over source 0, shared by the gather
// template and the stamps: both state the gather's fields (`gather_kernel()`,
// the box, `alpha_in`).

// The source's alpha at a canvas pixel as the warp's source holds it: its
// plane when `alpha_in`, 1 otherwise (premultiplying by 1 is exact).
fn gather_src_alpha(x: i32, y: i32) -> f32 {
    if (gather_alpha_in() == 1u) {
        return src_alpha(0u, x, y);
    }
    return 1.0;
}

// One tap of a line, `w` its weight across: the source premultiplied into
// `line`, its alpha into `line_a`.
fn gather_tap(ix: i32, iy: i32, w: f32, c0: u32, c1: u32, line: ptr<function, vec3<f32>>, line_a: ptr<function, f32>) {
    let a = gather_src_alpha(ix, iy);
    for (var c = c0; c < c1; c++) {
        (*line)[c] += w * (src_sample(0u, ix, iy, c) * a);
    }
    *line_a += w * a;
}

// What a group's taps gathered, into `out`, and its alpha.
fn gather_finish(acc: vec3<f32>, alpha_acc: f32, c0: u32, c1: u32, out: ptr<function, vec3<f32>>) -> f32 {
    for (var c = c0; c < c1; c++) {
        var v = acc[c];
        if (gather_alpha_in() == 1u) {
            v = select(0.0, v / alpha_acc, alpha_acc >= GATHER_UNPREMULTIPLY_FLOOR);
        }
        (*out)[c] = v;
    }
    return clamp(alpha_acc, 0.0, 1.0);
}

// Whether every tap of `m`, held to the box, falls to one side of the
// source: each then reads colour 0 and, when `alpha_in`, alpha 0, so the sums
// of weights times zeros are exactly 0, and so is what is divided out of them
// (`alpha_acc` 0 is under the floor). Without `alpha_in` the alpha gathered is
// the sum of the weights, not 0. A box that ends on the source's own edge
// reads its pixels and is never clear on that side.
fn gather_clear(m: vec4<f32>) -> bool {
    if (gather_alpha_in() != 1u) {
        return false;
    }
    let d = src_desc(0u);
    let base = vec2<i32>(floor(m.xy - 0.5));
    let reach = vec2<i32>(gather_reach(gather_kernel(), m.z), gather_reach(gather_kernel(), m.w));
    let lo = vec2<i32>(gather_lo_x(), gather_lo_y());
    let hi = vec2<i32>(gather_hi_x(), gather_hi_y());
    let first = clamp(base - reach + 1, lo, hi);
    let last = clamp(base + reach, lo, hi);
    return any(last < vec2<i32>(d.x, d.y)) || any(first >= vec2<i32>(d.x + i32(d.w), d.y + i32(d.h)));
}

// Channels c0..c1 of the source gathered at `m`, into `out` (colour) and
// the alpha they gathered. The two loops are one but for their arrays'
// length (`gather_unit_axis`).
fn gather_unit_group(m: vec4<f32>, c0: u32, c1: u32, out: ptr<function, vec3<f32>>) -> f32 {
    var wx: array<f32, 6>;
    var wy: array<f32, 6>;
    let ax = gather_unit_axis(gather_kernel(), m.x - 0.5, &wx);
    let ay = gather_unit_axis(gather_kernel(), m.y - 0.5, &wy);
    var acc = vec3<f32>(0.0, 0.0, 0.0);
    var alpha_acc = 0.0;
    for (var ty = 0; ty < ay.n; ty++) {
        let iy = clamp(ay.first + ty, gather_lo_y(), gather_hi_y());
        var line = vec3<f32>(0.0, 0.0, 0.0);
        var line_a = 0.0;
        for (var tx = 0; tx < ax.n; tx++) {
            let ix = clamp(ax.first + tx, gather_lo_x(), gather_hi_x());
            gather_tap(ix, iy, wx[tx], c0, c1, &line, &line_a);
        }
        for (var c = c0; c < c1; c++) {
            acc[c] += wy[ty] * line[c];
        }
        alpha_acc += wy[ty] * line_a;
    }
    return gather_finish(acc, alpha_acc, c0, c1, out);
}

fn gather_wide_group(m: vec4<f32>, c0: u32, c1: u32, out: ptr<function, vec3<f32>>) -> f32 {
    var wx: array<f32, 48>;
    var wy: array<f32, 48>;
    let ax = gather_axis(gather_kernel(), m.x - 0.5, m.z, &wx);
    let ay = gather_axis(gather_kernel(), m.y - 0.5, m.w, &wy);
    var acc = vec3<f32>(0.0, 0.0, 0.0);
    var alpha_acc = 0.0;
    for (var ty = 0; ty < ay.n; ty++) {
        let iy = clamp(ay.first + ty, gather_lo_y(), gather_hi_y());
        var line = vec3<f32>(0.0, 0.0, 0.0);
        var line_a = 0.0;
        for (var tx = 0; tx < ax.n; tx++) {
            let ix = clamp(ax.first + tx, gather_lo_x(), gather_hi_x());
            gather_tap(ix, iy, wx[tx], c0, c1, &line, &line_a);
        }
        for (var c = c0; c < c1; c++) {
            acc[c] += wy[ty] * line[c];
        }
        alpha_acc += wy[ty] * line_a;
    }
    return gather_finish(acc, alpha_acc, c0, c1, out);
}

// `out` starts as zeros, which a clear point leaves.
fn gather_kernel_group(m: vec4<f32>, c0: u32, c1: u32, out: ptr<function, vec3<f32>>) -> f32 {
    if (gather_clear(m)) {
        return 0.0;
    }
    if (all(m.zw <= vec2<f32>(GATHER_WIDEN_ABOVE, GATHER_WIDEN_ABOVE))) {
        return gather_unit_group(m, c0, c1, out);
    }
    return gather_wide_group(m, c0, c1, out);
}

fn gather_same(a: vec4<f32>, b: vec4<f32>) -> bool {
    return all(bitcast<vec2<u32>>(a.xy) == bitcast<vec2<u32>>(b.xy));
}

// Channels c0..c1 read at `m` into `out`, and the alpha they gathered (green's,
// where they hold it): Nearest reads the pixel holding the point, a kernel
// gathers.
fn gather_point(m: vec4<f32>, c0: u32, c1: u32, out: ptr<function, vec3<f32>>) -> f32 {
    if (gather_kernel() != 0u) {
        return gather_kernel_group(m, c0, c1, out);
    }
    let ix = clamp(i32(floor(m.x)), gather_lo_x(), gather_hi_x());
    let iy = clamp(i32(floor(m.y)), gather_lo_y(), gather_hi_y());
    let a = gather_src_alpha(ix, iy);
    for (var c = c0; c < c1; c++) {
        var v = src_sample(0u, ix, iy, c) * a;
        if (gather_alpha_in() == 1u && a > GATHER_EPSILON) {
            v = v / a;
        }
        (*out)[c] = v;
    }
    return a;
}
