// The resize template (`Resample`): `resize::resize_f32_with_alpha` over a
// canvas at the origin, transcribed. Alpha (when `alpha_in`) premultiplies
// the colour first; each axis is `fast_image_resize`'s convolution
// (`precompute_coefficients`: the input centre `(o + 0.5)·scale`, taps
// `floor(centre − r) ..< ceil(centre + r)` held inside the source, r the
// filter's support times max(scale, 1), weights `K((x + 0.5 − centre) /
// max(scale, 1))` over their sum) or, for Nearest, the pixel
// `floor(scale·(o + 0.5))`; an axis whose size does not change is copied.
// `pass_x` makes the output's columns over the source rows the source
// buffer holds, into the scratch (`ch + alpha` floats a pixel); `pass_y`
// makes the output's rows from it, divides the colour by the alpha (0
// below `resize::UNPREMULTIPLY_FLOOR`) and holds the alpha to 0..=1. Rows
// outside the held ones read 0, as the CPU's window holds zeros there.

const RESIZE_PI: f32 = 3.14159265358979;
const RESIZE_UNPREMULTIPLY_FLOOR: f32 = 1.5259022e-5; // 1 / 65535

fn resize_filter(x: f32) -> f32 {
    let a = abs(x);
    switch resize_kernel() {
        case 1u: {
            return select(0.0, 1.0 - a, a < 1.0);
        }
        case 2u: {
            if (a < 1.0) {
                return (1.5 * a - 2.5) * a * a + 1.0;
            }
            if (a < 2.0) {
                return (((a - 5.0) * a + 8.0) * a - 4.0) * -0.5;
            }
            return 0.0;
        }
        default: {
            if (a >= 3.0) {
                return 0.0;
            }
            var s = 1.0;
            if (a != 0.0) {
                let px = RESIZE_PI * a;
                s = sin(px) / px;
            }
            var t = 1.0;
            if (a != 0.0) {
                let px3 = RESIZE_PI * a / 3.0;
                t = sin(px3) / px3;
            }
            return s * t;
        }
    }
}

fn resize_support() -> f32 {
    return f32(resize_kernel());
}

fn resize_units() -> u32 {
    return max(src_desc(0u).ch, 1u) + resize_alpha_in();
}

// Source pixel (x, y) premultiplied, unit by unit: its colour channels, then
// the alpha; the lanes past `resize_units()` are 0.
fn resize_src(x: i32, y: i32) -> vec4<f32> {
    let ch = max(src_desc(0u).ch, 1u);
    var a = 1.0;
    if (resize_alpha_in() == 1u) {
        a = src_alpha(0u, x, y);
    }
    var v = vec4<f32>(0.0);
    for (var c = 0u; c < ch; c++) {
        v[c] = src_sample(0u, x, y, c) * a;
    }
    if (resize_alpha_in() == 1u) {
        v[ch] = a;
    }
    return v;
}

// The taps of output position `o` on an axis from `n_in` to `n_out`:
// (first, end) and the scale divisor, or the one Nearest pixel.
struct ResizeTaps {
    first: i32,
    end: i32,
    centre: f32,
    recip: f32,
}

fn resize_taps(o: i32, n_in: u32, n_out: u32) -> ResizeTaps {
    let scale = f32(n_in) / f32(n_out);
    let centre = (f32(o) + 0.5) * scale;
    if (resize_kernel() == 0u) {
        let k = min(i32(floor(scale * 0.5 + scale * f32(o))), i32(n_in) - 1);
        return ResizeTaps(k, k + 1, 0.0, 0.0);
    }
    let fs = max(scale, 1.0);
    let r = resize_support() * fs;
    let first = i32(max(floor(centre - r), 0.0));
    let end = i32(min(ceil(centre + r), f32(n_in)));
    return ResizeTaps(first, end, centre - 0.5, 1.0 / fs);
}

fn resize_weight(t: ResizeTaps, x: i32) -> f32 {
    if (resize_kernel() == 0u) {
        return 1.0;
    }
    return resize_filter((f32(x) - t.centre) * t.recip);
}

@compute @workgroup_size(256)
fn pass_x(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let i = thread_index(gid, groups);
    if (i >= p[0]) {
        return;
    }
    let d = out_desc();
    let s = src_desc(0u);
    let ox = i % d.w;
    let row = i / d.w;
    let x = d.x + i32(ox);
    let y = s.y + i32(row);
    let units = resize_units();
    var v = vec4<f32>(0.0);
    if (resize_dst_w() == resize_src_w()) {
        v = resize_src(x, y);
    } else {
        let t = resize_taps(x, resize_src_w(), resize_dst_w());
        var sum = 0.0;
        for (var sx = t.first; sx < t.end; sx++) {
            sum += resize_weight(t, sx);
        }
        for (var sx = t.first; sx < t.end; sx++) {
            let raw = resize_weight(t, sx);
            let w = select(raw, raw / sum, sum != 0.0);
            v += w * resize_src(sx, y);
        }
    }
    for (var k = 0u; k < units; k++) {
        tmp[i * units + k] = v[k];
    }
}

// The scratch's units at output column `ox` and source row `sy`: 0 for a
// row the source buffer does not hold.
fn resize_tmp(ox: u32, sy: i32) -> vec4<f32> {
    let s = src_desc(0u);
    var v = vec4<f32>(0.0);
    if (sy < s.y || sy >= s.y + i32(s.h)) {
        return v;
    }
    let units = resize_units();
    let at = (u32(sy - s.y) * out_desc().w + ox) * units;
    for (var k = 0u; k < units; k++) {
        v[k] = tmp[at + k];
    }
    return v;
}

@compute @workgroup_size(256)
fn pass_y(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let t = thread_index(gid, groups);
    let d = out_desc();
    let at = block_pixel(t, d.w, vec2<u32>(32u, 8u));
    if (t >= p[0] || at.x >= d.w || at.y >= d.h) {
        return;
    }
    let i = at.y * d.w + at.x;
    let ox = at.x;
    let y = d.y + i32(at.y);
    let units = resize_units();
    let ch = units - resize_alpha_in();
    var v = vec4<f32>(0.0);
    if (resize_dst_h() == resize_src_h()) {
        v = resize_tmp(ox, y);
    } else {
        let t = resize_taps(y, resize_src_h(), resize_dst_h());
        var sum = 0.0;
        for (var sy = t.first; sy < t.end; sy++) {
            sum += resize_weight(t, sy);
        }
        for (var sy = t.first; sy < t.end; sy++) {
            let raw = resize_weight(t, sy);
            let w = select(raw, raw / sum, sum != 0.0);
            v += w * resize_tmp(ox, sy);
        }
    }
    if (resize_alpha_in() == 1u) {
        let a = v[ch];
        for (var c = 0u; c < ch; c++) {
            put(i, c, select(v[c] / a, 0.0, a < RESIZE_UNPREMULTIPLY_FLOOR));
        }
        put_alpha(i, clamp(a, 0.0, 1.0));
    } else {
        for (var c = 0u; c < ch; c++) {
            put(i, c, v[c]);
        }
    }
}
