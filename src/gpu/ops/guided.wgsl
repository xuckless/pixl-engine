// `detail::fast_guided` and `fast_guided_colour`: the guide (source 0 or 1)
// has `channels` samples a pixel, one or three. The covariance is summed
// about its window's mean, so f32 keeps what the CPU keeps in f64.
// pass 0 a cell's means of the guide, then of the plane (source 1); 1 a cell's
// coefficients a (one a channel) and b; 2 those averaged over the box; 3 the
// filtered plane from them (source 0) and the guide (source 1).
fn cell_of(i: u32) -> vec2<i32> {
    return vec2<i32>(i32(i) % guided_cells_w(), i32(i) / guided_cells_w());
}

fn means(i: u32) {
    let s = guided_side();
    let c = (cell_of(i) + vec2<i32>(guided_cell_x(), guided_cell_y())) * s;
    let at = vec2<i32>(guided_at_x(), guided_at_y());
    let lo = max(c, at) - at;
    let hi = min(c + vec2<i32>(s, s), at + vec2<i32>(guided_w(), guided_h())) - at;
    let n = guided_channels();
    var sum = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    for (var y = lo.y; y < hi.y; y++) {
        for (var x = lo.x; x < hi.x; x++) {
            let k = u32(y * guided_w() + x);
            for (var g = 0u; g < n; g++) {
                sum[g] += src_value(0u, k * n + g);
            }
            sum[n] += src_value(1u, k);
        }
    }
    let size = hi - lo;
    for (var g = 0u; g <= n; g++) {
        dst[i * (n + 1u) + g] = sum[g] / f32(size.x * size.y);
    }
}

// A cell's words of source 0, the unused ones 0.
fn cell(x: i32, y: i32) -> vec4<f32> {
    let n = guided_channels() + 1u;
    let k = u32(y * guided_cells_w() + x) * n;
    var v = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    for (var g = 0u; g < n; g++) {
        v[g] = src_value(0u, k + g);
    }
    return v;
}

fn window_mean(lo: vec2<i32>, hi: vec2<i32>) -> vec4<f32> {
    var sum = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    for (var y = lo.y; y <= hi.y; y++) {
        for (var x = lo.x; x <= hi.x; x++) {
            sum += cell(x, y);
        }
    }
    let size = hi - lo + vec2<i32>(1, 1);
    return sum / f32(size.x * size.y);
}

// (S + eps I) a = v by LDL', S's upper triangle in `d` (00, 11, 22) and `o`
// (01, 02, 12); 0 when it is not positive definite.
fn solve(d0: vec3<f32>, o: vec3<f32>, v: vec3<f32>) -> vec3<f32> {
    let d = d0 + vec3<f32>(guided_epsilon(), guided_epsilon(), guided_epsilon());
    let l10 = o.x / d.x;
    let l20 = o.y / d.x;
    let p1 = d.y - l10 * o.x;
    let m = o.z - l20 * o.x;
    let l21 = m / p1;
    let p2 = d.z - l20 * o.y - l21 * m;
    if (!(d.x > 0.0 && p1 > 0.0 && p2 > 0.0)) {
        return vec3<f32>(0.0, 0.0, 0.0);
    }
    let y1 = v.y - l10 * v.x;
    let y2 = v.z - l20 * v.x - l21 * y1;
    let a2 = y2 / p2;
    let a1 = y1 / p1 - l21 * a2;
    return vec3<f32>(v.x / d.x - l10 * a1 - l20 * a2, a1, a2);
}

fn put_cell(i: u32, v: vec4<f32>) {
    let n = guided_channels() + 1u;
    for (var g = 0u; g < n; g++) {
        dst[i * n + g] = v[g];
    }
}

fn coefficients(i: u32, lo: vec2<i32>, hi: vec2<i32>) {
    let mean = window_mean(lo, hi);
    let n = guided_channels();
    var d = vec3<f32>(0.0, 0.0, 0.0);
    var o = vec3<f32>(0.0, 0.0, 0.0);
    var v = vec3<f32>(0.0, 0.0, 0.0);
    for (var y = lo.y; y <= hi.y; y++) {
        for (var x = lo.x; x <= hi.x; x++) {
            let e = cell(x, y) - mean;
            let g = select(vec3<f32>(e.x, 0.0, 0.0), e.xyz, n == 3u);
            d += g * g;
            o += vec3<f32>(g.x * g.y, g.x * g.z, g.y * g.z);
            v += g * e[n];
        }
    }
    let size = hi - lo + vec2<i32>(1, 1);
    let count = f32(size.x * size.y);
    let a = solve(d / count, o / count, v / count);
    var out = vec4<f32>(a, 0.0);
    out[n] = mean[n] - dot(a, select(vec3<f32>(mean.x, 0.0, 0.0), mean.xyz, n == 3u));
    put_cell(i, out);
}

// Where frame pixel `k` falls between cell centres: the cell before it here,
// the one after, and the way between.
struct Between {
    start: i32,
    stop: i32,
    t: f32,
}

fn between(k: i32, first: i32, cells: i32) -> Between {
    // Cell k / s's own centre is at most half a cell away: the fraction from
    // the whole numbers.
    let s = guided_side();
    let twice = 2 * (k % s) + 1 - s;
    var i = k / s - first;
    var t = f32(twice) / f32(2 * s);
    if (twice < 0) {
        i -= 1;
        t += 1.0;
    }
    if (i < 0) {
        return Between(0, 0, 0.0);
    }
    return Between(min(i, cells - 1), min(i + 1, cells - 1), t);
}

fn filtered(i: u32) {
    let x = between(i32(i) % guided_w() + guided_at_x(), guided_cell_x(), guided_cells_w());
    let y = between(i32(i) / guided_w() + guided_at_y(), guided_cell_y(), guided_cells_h());
    let a = cell(x.start, y.start);
    let b = cell(x.start, y.stop);
    let top = a + x.t * (cell(x.stop, y.start) - a);
    let bottom = b + x.t * (cell(x.stop, y.stop) - b);
    let c = top + y.t * (bottom - top);
    let n = guided_channels();
    var v = c[n];
    for (var g = 0u; g < n; g++) {
        v += c[g] * src_value(1u, i * n + g);
    }
    dst[i] = clamp(v, 0.0, 1.0);
}

fn body(i: u32, _x: i32, _y: i32) {
    switch guided_pass() {
        case 0u: {
            means(i);
        }
        case 3u: {
            filtered(i);
        }
        default: {
            let c = cell_of(i);
            let r = vec2<i32>(guided_radius(), guided_radius());
            let lo = max(c - r, vec2<i32>(0, 0));
            let hi = min(c + r, vec2<i32>(guided_cells_w() - 1, guided_cells_h() - 1));
            if (guided_pass() == 1u) {
                coefficients(i, lo, hi);
            } else {
                put_cell(i, window_mean(lo, hi));
            }
        }
    }
}
