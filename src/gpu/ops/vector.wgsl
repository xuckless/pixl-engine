// The document's vector rasteriser in f32 (`document.rs`, f64 there): a
// paint (`ResolvedPaint::at`: 0 solid, 1 linear, 2 radial, its stops first
// in `data`, four words each; 3 the tile on source 1, `paint::tile_table`)
// times a coverage (`vector_mode`: 0 none, the image opaque; 1 the plane on
// source 0; 2 `fill_coverage` of the flats; 3 `stroke_coverage` of the
// runs). `data` holds the stops, a stroke's width profile (position and
// multiplier), then at `vector_flats` the flats (`flats.wgsl`) or the runs:
// `n`, a loop, the caps at its start and end (0 Butt, 1 Round, 2 Square), the
// arc length where it begins and its subpath's whole, then n points.
const RUN_HEAD: u32 = 6u;

fn flat_data(i: u32) -> f32 {
    return vector_data(i);
}

// `StrokeRun::width_at`, the profile's multiplier (`WidthProfile::at`) at
// `arc` along the run at `at`.
fn width_at(at: u32, arc: f32) -> f32 {
    let n = vector_profile_count();
    if (n == 0u) {
        return vector_width();
    }
    let total = vector_data(at + 5u);
    var t = 0.0;
    if (total > 0.0) {
        t = clamp((vector_data(at + 4u) + arc) / total, 0.0, 1.0);
    }
    let first = vector_flats() - 2u * n;
    var times = vector_data(first + 1u);
    for (var i = 1u; i < n; i++) {
        let a = vec2<f32>(vector_data(first + 2u * i - 2u), vector_data(first + 2u * i - 1u));
        let b = vec2<f32>(vector_data(first + 2u * i), vector_data(first + 2u * i + 1u));
        if (t > a.x) {
            times = mix(a.y, b.y, min((t - a.x) / (b.x - a.x), 1.0));
        }
    }
    return vector_width() * times;
}

// `open_excess` of the run at `at`.
fn open_excess(p: vec2<f32>, at: u32, n: u32) -> f32 {
    let caps = vec2<u32>(u32(vector_data(at + 2u)), u32(vector_data(at + 3u)));
    let pts = at + RUN_HEAD;
    if (n == 1u) {
        return select(length(p - flat_point(pts)) - width_at(at, 0.0) / 2.0, 3.4e38, caps.x + caps.y == 0u);
    }
    let last = n - 2u;
    var m = 3.4e38;
    var arc = 0.0;
    // How far along the segment before this one `p` lies.
    var before = 0.0;
    for (var i = 0u; i < n - 1u; i++) {
        let a = flat_point(pts + 2u * i);
        let b = flat_point(pts + 2u * (i + 1u));
        let d = b - a;
        let dd = d.x * d.x + d.y * d.y;
        if (dd <= 0.0) {
            continue;
        }
        let l = sqrt(dd);
        let t = ((p.x - a.x) * d.x + (p.y - a.y) * d.y) / dd;
        let across = abs((p.x - a.x) * d.y - (p.y - a.y) * d.x) / l;
        let hw = width_at(at, arc + clamp(t, 0.0, 1.0) * l) / 2.0;
        // How far past the path's own start and end `p` lies.
        let past = vec2<f32>(-t * l, (t - 1.0) * l);
        let here = vec2<bool>(i == 0u, i == last);
        var body = across - hw;
        for (var k = 0u; k < 2u; k++) {
            if (here[k] && caps[k] == 0u) {
                body = max(body, past[k]);
            }
        }
        for (var k = 0u; k < 2u; k++) {
            if (!here[k] || past[k] <= 0.0) {
                continue;
            }
            if (caps[k] == 0u) {
                m = min(m, body);
            } else if (caps[k] == 1u) {
                m = min(m, length(p - select(a, b, k == 1u)) - hw);
            } else {
                m = min(m, length(vec2<f32>(across, max(past[k] - hw, 0.0))) - hw);
            }
        }
        if (t >= 0.0 && t <= 1.0) {
            m = min(m, body);
        } else if (t < 0.0 && i > 0u && before >= 1.0) {
            // A join covers the wedge between its two segments only.
            m = min(m, length(p - a) - hw);
        }
        before = t;
        arc += l;
    }
    return m;
}

// How far `p` lies outside the band of the loop at `at` (negative inside), its
// width the one at the closest point.
fn loop_excess(p: vec2<f32>, at: u32, n: u32) -> f32 {
    let pts = at + RUN_HEAD;
    var d = 3.4e38;
    var closest = 0.0;
    var arc = 0.0;
    for (var i = 0u; i < n; i++) {
        let a = flat_point(pts + 2u * i);
        let b = flat_point(pts + 2u * ((i + 1u) % n));
        let l = length(b - a);
        let near = seg_near(p, a, b);
        if (near.x < d) {
            d = near.x;
            closest = arc + near.y * l;
        }
        arc += l;
    }
    let sd = select(d, -d, loop_parity(p, pts, n));
    let w = width_at(at, closest);
    var band = vec2<f32>(-w / 2.0, w / 2.0);
    if (vector_align() == 0u) {
        band = vec2<f32>(-w, 0.0);
    } else if (vector_align() == 2u) {
        band = vec2<f32>(0.0, w);
    }
    return max(band.x - sd, sd - band.y);
}

// `stroke_coverage`: the most of the runs' bands, times the stroke's opacity.
fn stroke_cov(p: vec2<f32>) -> f32 {
    var cov = 0.0;
    var at = vector_flats();
    for (var f = 0u; f < vector_flat_count(); f++) {
        let n = u32(vector_data(at));
        var outside = 0.0;
        if (vector_data(at + 1u) == 1.0) {
            outside = loop_excess(p, at, n);
        } else {
            outside = open_excess(p, at, n);
        }
        cov = max(cov, clamp(0.5 - outside, 0.0, 1.0));
        at += RUN_HEAD + 2u * n;
    }
    return cov * vector_opacity();
}

// The document's `gradient_at`.
fn stops_at(t: f32) -> vec3<f32> {
    let n = vector_stop_count();
    let first = vec3<f32>(vector_data(1u), vector_data(2u), vector_data(3u));
    let l = 4u * (n - 1u);
    let last = vec3<f32>(vector_data(l + 1u), vector_data(l + 2u), vector_data(l + 3u));
    if (t <= vector_data(0u)) {
        return first;
    }
    if (t >= vector_data(l)) {
        return last;
    }
    for (var k = 1u; k < n; k++) {
        let a = vector_data(4u * (k - 1u));
        let b = vector_data(4u * k);
        if (t >= a && t <= b) {
            var u = 0.0;
            if (b > a) {
                u = (t - a) / (b - a);
            }
            let ca = vec3<f32>(vector_data(4u * k - 3u), vector_data(4u * k - 2u), vector_data(4u * k - 1u));
            let cb = vec3<f32>(vector_data(4u * k + 1u), vector_data(4u * k + 2u), vector_data(4u * k + 3u));
            return ca + u * (cb - ca);
        }
    }
    return last;
}

fn paint_at(p: vec2<f32>) -> vec3<f32> {
    let a = vector_a();
    switch vector_paint() {
        case 1u: {
            let d = vector_b() - a;
            let dd = d.x * d.x + d.y * d.y;
            var t = 0.0;
            if (dd > 0.0) {
                t = clamp(((p.x - a.x) * d.x + (p.y - a.y) * d.y) / dd, 0.0, 1.0);
            }
            return stops_at(t);
        }
        case 2u: {
            var t = 0.0;
            if (vector_radius() > 0.0) {
                t = clamp(length(p - a) / vector_radius(), 0.0, 1.0);
            }
            return stops_at(t);
        }
        default: {
            return vector_solid();
        }
    }
}

fn body(i: u32, x: i32, y: i32) {
    let p = (vec2<f32>(f32(x), f32(y)) + vec2<f32>(0.5, 0.5)) / vector_per_canvas();
    var cov = 1.0;
    switch vector_mode() {
        case 1u: {
            cov = src_sample(0u, x, y, 0u);
        }
        case 2u: {
            cov = fill_cov(p, vector_flats(), vector_flat_count(), vector_rule(), vector_inverted());
        }
        case 3u: {
            cov = stroke_cov(p);
        }
        default: {}
    }
    if (cov <= 0.0) {
        put_rgb(i, vec3<f32>(0.0, 0.0, 0.0));
        put_alpha(i, 0.0);
        return;
    }
    if (vector_paint() == 3u) {
        let d = out_desc();
        let texel = d.w + d.h + 4u * (src1[i % d.w] + src1[d.w + i / d.w]);
        put_rgb(i, vec3<f32>(src_value(1u, texel), src_value(1u, texel + 1u), src_value(1u, texel + 2u)));
        put_alpha(i, cov * src_value(1u, texel + 3u));
        return;
    }
    put_rgb(i, paint_at(p));
    put_alpha(i, cov);
}
