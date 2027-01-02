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

fn gather_kernel_pixel(i: u32, x: i32, y: i32) {
    let ch = max(out_desc().ch, 1u);
    let green = select(0u, 1u, ch == 3u);
    var rgb = vec3<f32>(0.0, 0.0, 0.0);
    var alpha = 1.0;
    let m0 = map(x, y, 0u);
    var one_point = true;
    for (var c = 1u; c < ch; c++) {
        one_point = one_point && gather_same(map(x, y, c), m0);
    }
    if (one_point) {
        alpha = gather_point(m0, 0u, ch, &rgb);
    } else {
        for (var c = 0u; c < ch; c++) {
            let a = gather_point(map(x, y, c), c, c + 1u, &rgb);
            if (c == green) {
                alpha = a;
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

fn gather_inside(d: Desc, x: i32, y: i32) -> bool {
    return inside(d, x, y);
}

fn gather_desc() -> Desc {
    return src_desc(0u);
}

fn gather_value(i: u32) -> f32 {
    return src_value(0u, i);
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let t = thread_index(gid, groups);
    let d = out_desc();
    let at = block_pixel(t, d.w, vec2<u32>(16u, 16u));
    if (t >= p[0] || at.x >= d.w || at.y >= d.h) {
        return;
    }
    let i = at.y * d.w + at.x;
    let x = d.x + i32(at.x);
    let y = d.y + i32(at.y);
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
