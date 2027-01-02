// `warp::PointSampler` at one map's point over one source, shared by the gather
// template and the stamps: both state the source (`gather_desc()`,
// `gather_value(i)`) and what is read of it (`gather_kernel()`, the box,
// `alpha_in`), and `gather_inside(d, x, y)`: whether a canvas pixel holds a
// sample (a rectangle inside the source; all else reads clear).

// The source (`d`, its descriptor, read once for all the taps) at a canvas
// pixel as the warp's source holds it: channels c0..c1 premultiplied, and its
// alpha, its plane's when `alpha_in`, 1 otherwise (premultiplying by 1 is
// exact). Outside it all is 0, but for an alpha that is not read.
fn gather_texel(d: Desc, x: i32, y: i32, c0: u32, c1: u32) -> vec4<f32> {
    if (!gather_inside(d, x, y)) {
        return vec4<f32>(0.0, 0.0, 0.0, select(1.0, 0.0, gather_alpha_in() == 1u));
    }
    let i = pixel_of(d, x, y);
    var a = 1.0;
    if (gather_alpha_in() == 1u && d.alpha == 1u) {
        a = gather_value(d.w * d.h * d.ch + i);
    }
    let o = i * max(d.ch, 1u);
    if (c1 - c0 == 3u) {
        return vec4<f32>(vec3<f32>(gather_value(o), gather_value(o + 1u), gather_value(o + 2u)) * a, a);
    }
    var v = vec4<f32>(0.0, 0.0, 0.0, a);
    for (var c = c0; c < c1; c++) {
        v[c] = gather_value(o + c) * a;
    }
    return v;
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
    let d = gather_desc();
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
    let d = gather_desc();
    var acc = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    let first = vec2<i32>(ax.first, ay.first);
    if (gather_whole(d, first, ax.n, c0, c1)) {
        let planes = d.w * d.h * 3u;
        var i = pixel_of(d, first.x, first.y);
        for (var ty = 0; ty < ay.n; ty++) {
            var line = vec4<f32>(0.0, 0.0, 0.0, 0.0);
            for (var tx = 0; tx < ax.n; tx++) {
                line += wx[tx] * gather_known(d, i + u32(tx), planes);
            }
            acc += wy[ty] * line;
            i += d.w;
        }
        return gather_finish(acc.xyz, acc.w, c0, c1, out);
    }
    for (var ty = 0; ty < ay.n; ty++) {
        let iy = clamp(ay.first + ty, gather_lo_y(), gather_hi_y());
        var line = vec4<f32>(0.0, 0.0, 0.0, 0.0);
        for (var tx = 0; tx < ax.n; tx++) {
            let ix = clamp(ax.first + tx, gather_lo_x(), gather_hi_x());
            line += wx[tx] * gather_texel(d, ix, iy, c0, c1);
        }
        acc += wy[ty] * line;
    }
    return gather_finish(acc.xyz, acc.w, c0, c1, out);
}

fn gather_wide_group(m: vec4<f32>, c0: u32, c1: u32, out: ptr<function, vec3<f32>>) -> f32 {
    var wx: array<f32, 48>;
    var wy: array<f32, 48>;
    let ax = gather_axis(gather_kernel(), m.x - 0.5, m.z, &wx);
    let ay = gather_axis(gather_kernel(), m.y - 0.5, m.w, &wy);
    let d = gather_desc();
    var acc = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    for (var ty = 0; ty < ay.n; ty++) {
        let iy = clamp(ay.first + ty, gather_lo_y(), gather_hi_y());
        var line = vec4<f32>(0.0, 0.0, 0.0, 0.0);
        for (var tx = 0; tx < ax.n; tx++) {
            let ix = clamp(ax.first + tx, gather_lo_x(), gather_hi_x());
            line += wx[tx] * gather_texel(d, ix, iy, c0, c1);
        }
        acc += wy[ty] * line;
    }
    return gather_finish(acc.xyz, acc.w, c0, c1, out);
}

// Bilinear's group at any scale: the sums of `gather_wide_group`, each weight
// worked out where it is used, which costs less than an array to keep it in.
fn gather_tent_group(m: vec4<f32>, c0: u32, c1: u32, out: ptr<function, vec3<f32>>) -> f32 {
    let d = gather_desc();
    let f = vec2<f32>(gather_widening(m.z), gather_widening(m.w));
    let s = m.xy - vec2<f32>(0.5, 0.5);
    let taps = gather_tent_taps(s, f);
    let first = taps.xy;
    let n = taps.zw;
    let across = gather_tent_sum(s.x, first.x, n.x, f.x);
    let down = gather_tent_sum(s.y, first.y, n.y, f.y);
    // Only of a point that is nowhere: a tap of any other lies under a pixel off.
    if (!(across > 0.0 && down > 0.0)) {
        return 0.0;
    }
    var acc = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    for (var ty = 0; ty < n.y; ty++) {
        let iy = clamp(first.y + ty, gather_lo_y(), gather_hi_y());
        var line = vec4<f32>(0.0, 0.0, 0.0, 0.0);
        for (var tx = 0; tx < n.x; tx++) {
            let ix = clamp(first.x + tx, gather_lo_x(), gather_hi_x());
            let w = gather_weight(1u, (s.x - f32(first.x + tx)) / f.x) / across;
            line += w * gather_texel(d, ix, iy, c0, c1);
        }
        acc += gather_weight(1u, (s.y - f32(first.y + ty)) / f.y) / down * line;
    }
    return gather_finish(acc.xyz, acc.w, c0, c1, out);
}

// Whether the `n` texels from `first` are all of the picture's own and inside the
// box, and what is read of them its three channels and its alpha: then none of
// them needs a test or a clamp of its own.
fn gather_whole(d: Desc, first: vec2<i32>, n: i32, c0: u32, c1: u32) -> bool {
    let lo = vec2<i32>(gather_lo_x(), gather_lo_y());
    let hi = vec2<i32>(gather_hi_x(), gather_hi_y());
    let last = first + n - 1;
    return gather_alpha_in() == 1u && c0 == 0u && c1 == 3u && d.ch == 3u
        && all(first >= lo) && all(last <= hi)
        && gather_inside(d, first.x, first.y) && gather_inside(d, last.x, last.y);
}

// Texel `i` of `d`, a picture of three channels whose alpha plane, where it has
// one, begins at `planes`: premultiplied.
fn gather_known(d: Desc, i: u32, planes: u32) -> vec4<f32> {
    let o = 3u * i;
    let c = vec3<f32>(gather_value(o), gather_value(o + 1u), gather_value(o + 2u));
    if (d.alpha == 0u) {
        return vec4<f32>(c, 1.0);
    }
    let a = gather_value(planes + i);
    return vec4<f32>(c * a, a);
}

// Bilinear at a scale that makes nothing smaller, where its four texels are all
// of the picture's three channels and alpha and inside the box: the sums of
// `gather_tent_group`, whose two weights an axis add up to 1. `first` is the
// first texel.
fn gather_bilinear(d: Desc, first: vec2<i32>, f: vec2<f32>, out: ptr<function, vec3<f32>>) -> f32 {
    let planes = d.w * d.h * 3u;
    let i = pixel_of(d, first.x, first.y);
    let top = (1.0 - f.x) * gather_known(d, i, planes) + f.x * gather_known(d, i + 1u, planes);
    let low = (1.0 - f.x) * gather_known(d, i + d.w, planes) + f.x * gather_known(d, i + d.w + 1u, planes);
    let acc = (1.0 - f.y) * top + f.y * low;
    return gather_finish(acc.xyz, acc.w, 0u, 3u, out);
}

// `out` starts as zeros, which a clear point leaves.
fn gather_kernel_group(m: vec4<f32>, c0: u32, c1: u32, out: ptr<function, vec3<f32>>) -> f32 {
    if (gather_clear(m)) {
        return 0.0;
    }
    if (gather_kernel() == 1u) {
        let d = gather_desc();
        let at = floor(m.xy - 0.5);
        let first = vec2<i32>(at);
        if (all(m.zw <= vec2<f32>(GATHER_WIDEN_ABOVE, GATHER_WIDEN_ABOVE)) && gather_whole(d, first, 2, c0, c1)) {
            return gather_bilinear(d, first, m.xy - 0.5 - at, out);
        }
        return gather_tent_group(m, c0, c1, out);
    }
    // The lean build is asked for nothing that is made smaller (`spec::Build`).
    if (!WHOLE || all(m.zw <= vec2<f32>(GATHER_WIDEN_ABOVE, GATHER_WIDEN_ABOVE))) {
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
    let v = gather_texel(gather_desc(), ix, iy, c0, c1);
    for (var c = c0; c < c1; c++) {
        (*out)[c] = select(v[c], v[c] / v.w, gather_alpha_in() == 1u && v.w > GATHER_EPSILON);
    }
    return v.w;
}
