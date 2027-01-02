// `SvgFilter` (svg_filter.rs), one pass of it a dispatch: `kind` says which.
// A result is premultiplied RGBA on the filter region, three colour channels
// and an alpha plane; outside `area` (x0, y0, x1, y1) it is clear. Blend's
// modes are `blend.wgsl`'s.

fn sf_unit(v: f32) -> f32 {
    return select(0.0, min(v, 1.0), v > 0.0);
}

fn sf_premultiplied(c: vec4<f32>) -> vec4<f32> {
    let a = sf_unit(c.w);
    return vec4<f32>(sf_unit(c.x) * a, sf_unit(c.y) * a, sf_unit(c.z) * a, a);
}

// Held to 0..=1, the colour to the alpha.
fn sf_held(c: vec4<f32>) -> vec4<f32> {
    let a = sf_unit(c.w);
    return min(vec4<f32>(sf_unit(c.x), sf_unit(c.y), sf_unit(c.z), a), vec4<f32>(a, a, a, a));
}

fn sf_straight(c: vec4<f32>) -> vec4<f32> {
    if (c.w > 0.0) {
        return vec4<f32>(c.x / c.w, c.y / c.w, c.z / c.w, c.w);
    }
    return vec4<f32>(0.0, 0.0, 0.0, 0.0);
}

// raw/look.rs's `srgb_encode` and `srgb_decode`.
fn sf_encode(v: f32) -> f32 {
    if (v <= 0.0031308) {
        return 12.92 * v;
    }
    return 1.055 * pow(v, 1.0 / 2.4) - 0.055;
}

fn sf_decode(v: f32) -> f32 {
    if (v <= 0.04045) {
        return v / 12.92;
    }
    return pow((v + 0.055) / 1.055, 2.4);
}

// Source k's pixel, clear outside it.
fn sf_at(k: u32, x: i32, y: i32) -> vec4<f32> {
    return vec4<f32>(src_rgb(k, x, y), src_alpha(k, x, y));
}

// Where a tap at `v` reads along an axis of `n` pixels from `lo` (0
// duplicate, 1 wrap, 2 none), and 1 where it reads at all.
fn sf_along(v: i32, lo: i32, n: i32) -> vec2<i32> {
    if (n <= 0) {
        return vec2<i32>(0, 0);
    }
    switch svg_filter_edge() {
        case 0u: {
            return vec2<i32>(clamp(v, lo, lo + n - 1), 1);
        }
        case 1u: {
            return vec2<i32>(lo + ((v - lo) % n + n) % n, 1);
        }
        default: {
            return vec2<i32>(v, select(0, 1, v >= lo && v < lo + n));
        }
    }
}

fn sf_bound(k: u32) -> i32 {
    return bitcast<i32>(p[svg_filter_bounds_at() + k]);
}

// One axis (`mode`) of the Gaussian: data is the radius, then the weights;
// bounds is the input's rectangle.
fn sf_blur(x: i32, y: i32) -> vec4<f32> {
    let axis = svg_filter_mode();
    let r = i32(svg_filter_data(0u));
    var sum = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    for (var j = -r; j <= r; j++) {
        var px = x;
        var py = y;
        if (axis == 0u) {
            px = x + j;
        } else {
            py = y + j;
        }
        let across = sf_along(px, sf_bound(0u), sf_bound(2u));
        let down = sf_along(py, sf_bound(1u), sf_bound(3u));
        if (across.y == 1 && down.y == 1) {
            sum += svg_filter_data(u32(j + r + 1)) * sf_at(0u, across.x, down.x);
        }
    }
    return sum;
}

// `feOffset`: bounds holds the whole pixels moved, data the fraction.
fn sf_offset(x: i32, y: i32) -> vec4<f32> {
    let x0 = x + sf_bound(0u);
    let y0 = y + sf_bound(1u);
    let u = svg_filter_data(0u);
    let v = svg_filter_data(1u);
    let c00 = sf_at(0u, x0, y0);
    if (u == 0.0 && v == 0.0) {
        return c00;
    }
    let c10 = sf_at(0u, x0 + 1, y0);
    let c01 = sf_at(0u, x0, y0 + 1);
    let c11 = sf_at(0u, x0 + 1, y0 + 1);
    let top = c00 + (c10 - c00) * u;
    let bottom = c01 + (c11 - c01) * u;
    return top + (bottom - top) * v;
}

// `powf` of a value in 0..=1: at 0, `pow` is undefined. A negative exponent's
// infinity stands as 2, or 0, which is what the clamp makes of it.
fn sf_pow(c: f32, e: f32, amplitude: f32) -> f32 {
    if (c > 0.0) {
        return pow(c, e);
    }
    if (e == 0.0) {
        return 1.0;
    }
    if (e < 0.0) {
        return select(0.0, 2.0, amplitude > 0.0);
    }
    return 0.0;
}

// `TransferFunction::apply` of channel `ch`: six words a channel (kind, three
// numbers, where its table begins, its length), then the tables.
fn sf_transfer(c: f32, ch: u32) -> f32 {
    let at = 6u * ch;
    let kind = u32(svg_filter_data(at));
    let a = svg_filter_data(at + 1u);
    let b = svg_filter_data(at + 2u);
    let o = svg_filter_data(at + 3u);
    let start = u32(svg_filter_data(at + 4u));
    let len = u32(svg_filter_data(at + 5u));
    switch kind {
        case 1u: {
            if (len == 1u) {
                return svg_filter_data(start);
            }
            let t = c * f32(len - 1u);
            let k = min(u32(t), len - 2u);
            let v = svg_filter_data(start + k);
            return v + (t - f32(k)) * (svg_filter_data(start + k + 1u) - v);
        }
        case 2u: {
            return svg_filter_data(start + min(u32(c * f32(len)), len - 1u));
        }
        case 3u: {
            return a * c + b;
        }
        case 4u: {
            if (c <= 0.0 && b < 0.0) {
                return sf_pow(c, b, a);
            }
            return a * sf_pow(c, b, a) + o;
        }
        default: {
            return c;
        }
    }
}

// `feColorMatrix`: twenty numbers, row by row.
fn sf_row(c: vec4<f32>, row: u32) -> f32 {
    let at = 5u * row;
    return svg_filter_data(at) * c.x + svg_filter_data(at + 1u) * c.y + svg_filter_data(at + 2u) * c.z + svg_filter_data(at + 3u) * c.w + svg_filter_data(at + 4u);
}

// A row of the 3 × 3 matrix in data, on `c`.
fn sf_mixed(c: vec3<f32>, row: u32) -> f32 {
    return dot(vec3<f32>(svg_filter_data(3u * row), svg_filter_data(3u * row + 1u), svg_filter_data(3u * row + 2u)), c);
}

fn sf_value(x: i32, y: i32) -> vec4<f32> {
    switch svg_filter_kind() {
        // The source picture into the region: linear, sRGB primaries.
        case 0u: {
            let a = src_alpha(0u, x, y);
            if (a <= 0.0) {
                return vec4<f32>(0.0, 0.0, 0.0, 0.0);
            }
            let c = src_colour(0u, x, y);
            return sf_premultiplied(vec4<f32>(sf_unit(sf_mixed(c, 0u)), sf_unit(sf_mixed(c, 1u)), sf_unit(sf_mixed(c, 2u)), a));
        }
        // Into linear light (mode 0), into sRGB code values (1), or as it is.
        case 2u: {
            let px = sf_at(0u, x, y);
            let to = svg_filter_mode();
            if (to > 1u) {
                return px;
            }
            if (px.w <= 0.0) {
                return vec4<f32>(0.0, 0.0, 0.0, 0.0);
            }
            let c = sf_straight(px);
            if (to == 0u) {
                return sf_premultiplied(vec4<f32>(sf_decode(c.x), sf_decode(c.y), sf_decode(c.z), c.w));
            }
            return sf_premultiplied(vec4<f32>(sf_encode(c.x), sf_encode(c.y), sf_encode(c.z), c.w));
        }
        // SourceAlpha.
        case 3u: {
            return vec4<f32>(0.0, 0.0, 0.0, sf_at(0u, x, y).w);
        }
        // feFlood, premultiplied by the packer.
        case 4u: {
            return vec4<f32>(svg_filter_data(0u), svg_filter_data(1u), svg_filter_data(2u), svg_filter_data(3u));
        }
        case 5u: {
            return sf_offset(x, y);
        }
        // feBlend of source 0 on source 1.
        case 6u: {
            let s = sf_at(0u, x, y);
            let b = sf_at(1u, x, y);
            let mixed = blend_rgb(svg_filter_mode(), sf_straight(b).xyz, sf_straight(s).xyz);
            let rgb = s.xyz * (1.0 - b.w) + b.xyz * (1.0 - s.w) + s.w * b.w * mixed;
            return sf_held(vec4<f32>(rgb, s.w + b.w * (1.0 - s.w)));
        }
        // feComposite (and each feMerge layer, Over what is under it).
        case 7u: {
            let a = sf_at(0u, x, y);
            let b = sf_at(1u, x, y);
            var f = vec2<f32>(1.0, 1.0 - a.w);
            switch svg_filter_mode() {
                case 1u: {
                    f = vec2<f32>(b.w, 0.0);
                }
                case 2u: {
                    f = vec2<f32>(1.0 - b.w, 0.0);
                }
                case 3u: {
                    f = vec2<f32>(b.w, 1.0 - a.w);
                }
                case 4u: {
                    f = vec2<f32>(1.0 - b.w, 1.0 - a.w);
                }
                case 5u: {
                    f = vec2<f32>(1.0, 1.0);
                }
                case 6u: {
                    return sf_held(svg_filter_data(0u) * a * b + svg_filter_data(1u) * a + svg_filter_data(2u) * b + svg_filter_data(3u));
                }
                default: {}
            }
            return sf_held(a * f.x + b * f.y);
        }
        case 8u: {
            let c = sf_straight(sf_at(0u, x, y));
            return sf_premultiplied(vec4<f32>(sf_row(c, 0u), sf_row(c, 1u), sf_row(c, 2u), sf_row(c, 3u)));
        }
        case 9u: {
            let c = sf_straight(sf_at(0u, x, y));
            return sf_premultiplied(vec4<f32>(sf_transfer(c.x, 0u), sf_transfer(c.y, 1u), sf_transfer(c.z, 2u), sf_transfer(c.w, 3u)));
        }
        case 10u: {
            return sf_blur(x, y);
        }
        default: {
            return vec4<f32>(0.0, 0.0, 0.0, 0.0);
        }
    }
}

fn body(i: u32, x: i32, y: i32) {
    // The last pass: straight, linear (mode 1 says the result is sRGB), back
    // from sRGB's primaries, on the rectangle asked.
    if (svg_filter_kind() == 1u) {
        let c = sf_straight(sf_at(0u, x, y));
        var light = c.xyz;
        if (svg_filter_mode() == 1u) {
            light = vec3<f32>(sf_decode(c.x), sf_decode(c.y), sf_decode(c.z));
        }
        put_rgb(i, vec3<f32>(sf_mixed(light, 0u), sf_mixed(light, 1u), sf_mixed(light, 2u)));
        put_alpha(i, c.w);
        return;
    }
    let a = svg_filter_area_at();
    var out = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    if (x >= bitcast<i32>(p[a]) && y >= bitcast<i32>(p[a + 1u]) && x < bitcast<i32>(p[a + 2u]) && y < bitcast<i32>(p[a + 3u])) {
        out = sf_value(x, y);
    }
    put_rgb(i, out.xyz);
    put_alpha(i, out.w);
}
