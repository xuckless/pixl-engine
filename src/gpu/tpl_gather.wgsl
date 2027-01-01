// The gather template: one thread per output pixel, each reading its source
// (source 0) where the body's `map(x, y, c)` says, through the sampler the
// template's `sampler` field names (spec.rs `Sampler`):
//
// 0 Kernel: `warp::PointSampler`. The point is in canvas pixels (pixel k's
//   centre at k + 0.5); per source axis the kernel's taps are placed at
//   `floor(s) - reach + 1 ..= floor(s) + reach` (s = point - 0.5), widened
//   by the map's minification f when f > 1 + 1e-6 (reach ⌈support·f⌉, f at
//   most 8, weights K(d / f)), normalised to sum 1, each tap's index clamped
//   to the box. Colour is premultiplied by the source's alpha when
//   `alpha_in` (the warp's source), each channel group summed row by row as
//   the CPU sums (a line across, then down), and divided by the alpha it
//   gathered (0 below `resize::UNPREMULTIPLY_FLOOR`); the output's alpha is
//   green's (grey's), held to 0..=1. Channels whose points agree share one
//   set of taps. Nearest reads the pixel holding each channel's point.
// 1 BilinearClamp: the effects' `Rgba::bilinear`, straight RGBA (grey read
//   as three equal channels, alpha 1 without a plane), the point (pixel k
//   at k) clamped to the box.
// 2 BilinearTransparent: `tracking::corner_pin`'s, 0 (all four) where the
//   point is outside the box.
// 3 BilinearZero: `PlaneOffset`'s, one plane, 0 outside the source.
//
// The body defines `map(x, y, c) -> vec4<f32>` (the point and the
// minification per source axis) and `post_alpha(x, y, a) -> f32` (the
// output's alpha after sampling: Framing's `Outside::Transparent`).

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

fn gather_kernel_pixel(i: u32, x: i32, y: i32) {
    let ch = max(out_desc().ch, 1u);
    let green = select(0u, 1u, ch == 3u);
    var rgb = vec3<f32>(0.0, 0.0, 0.0);
    var alpha = 1.0;
    if (gather_kernel() == 0u) {
        for (var c = 0u; c < ch; c++) {
            let m = map(x, y, c);
            let ix = clamp(i32(floor(m.x)), gather_lo_x(), gather_hi_x());
            let iy = clamp(i32(floor(m.y)), gather_lo_y(), gather_hi_y());
            let a = gather_src_alpha(ix, iy);
            var v = src_sample(0u, ix, iy, c) * a;
            if (gather_alpha_in() == 1u) {
                if (c == green) {
                    alpha = a;
                }
                if (a > GATHER_EPSILON) {
                    v = v / a;
                }
            }
            rgb[c] = v;
        }
    } else {
        let m0 = map(x, y, 0u);
        var one_point = true;
        for (var c = 1u; c < ch; c++) {
            one_point = one_point && gather_same(map(x, y, c), m0);
        }
        if (one_point) {
            alpha = gather_kernel_group(m0, 0u, ch, &rgb);
        } else {
            for (var c = 0u; c < ch; c++) {
                let a = gather_kernel_group(map(x, y, c), c, c + 1u, &rgb);
                if (c == green) {
                    alpha = a;
                }
            }
        }
    }
    for (var c = 0u; c < ch; c++) {
        put(i, c, rgb[c]);
    }
    put_alpha(i, post_alpha(x, y, alpha));
}

// The source's straight RGBA at a pixel index, clamped to the box
// (`Rgba::at`).
fn gather_rgba(x: i32, y: i32) -> vec4<f32> {
    let cx = clamp(x, gather_lo_x(), gather_hi_x());
    let cy = clamp(y, gather_lo_y(), gather_hi_y());
    let c = src_rgb(0u, cx, cy);
    var rgb = c;
    if (src_desc(0u).ch == 1u) {
        rgb = vec3<f32>(c.x, c.x, c.x);
    }
    return vec4<f32>(rgb, src_alpha(0u, cx, cy));
}

fn gather_bilinear_pixel(i: u32, x: i32, y: i32) {
    let m = map(x, y, 0u);
    let lo = vec2<f32>(f32(gather_lo_x()), f32(gather_lo_y()));
    let hi = vec2<f32>(f32(gather_hi_x()), f32(gather_hi_y()));
    var v = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    let inside = all(m.xy >= lo) && all(m.xy <= hi);
    if (gather_sampler() == 1u || inside) {
        let p = clamp(m.xy, lo, hi);
        let x0 = i32(floor(p.x));
        let y0 = i32(floor(p.y));
        let u = p.x - f32(x0);
        let w = p.y - f32(y0);
        let c00 = gather_rgba(x0, y0);
        let c10 = gather_rgba(x0 + 1, y0);
        let c01 = gather_rgba(x0, y0 + 1);
        let c11 = gather_rgba(x0 + 1, y0 + 1);
        let top = c00 + (c10 - c00) * u;
        let bot = c01 + (c11 - c01) * u;
        v = top + (bot - top) * w;
    }
    put_rgb(i, v.xyz);
    put_alpha(i, post_alpha(x, y, v.w));
}

fn gather_zero_pixel(i: u32, x: i32, y: i32) {
    let m = map(x, y, 0u);
    let x0 = i32(floor(m.x));
    let y0 = i32(floor(m.y));
    let tx = m.x - f32(x0);
    let ty = m.y - f32(y0);
    let a = src_sample(0u, x0, y0, 0u) * (1.0 - tx) + src_sample(0u, x0 + 1, y0, 0u) * tx;
    let b = src_sample(0u, x0, y0 + 1, 0u) * (1.0 - tx) + src_sample(0u, x0 + 1, y0 + 1, 0u) * tx;
    put(i, 0u, a * (1.0 - ty) + b * ty);
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let i = thread_index(gid, groups);
    if (i >= p[0]) {
        return;
    }
    let d = out_desc();
    let x = d.x + i32(i % d.w);
    let y = d.y + i32(i / d.w);
    switch gather_sampler() {
        case 0u: {
            gather_kernel_pixel(i, x, y);
        }
        case 1u, 2u: {
            gather_bilinear_pixel(i, x, y);
        }
        default: {
            gather_zero_pixel(i, x, y);
        }
    }
}
