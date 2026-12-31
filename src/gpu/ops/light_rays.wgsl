// `LightRays`: `taps` bilinear reads back along the streak, their mean
// screened over the pixel.
fn tap(q: vec2<f32>) -> vec3<f32> {
    let d = src_desc(0u);
    let last = vec2<f32>(f32(d.w - 1u), f32(d.h - 1u));
    let s = clamp(q, vec2<f32>(0.0, 0.0), last);
    let f = s - floor(s);
    let x0 = d.x + i32(floor(s.x));
    let y0 = d.y + i32(floor(s.y));
    let x1 = min(x0 + 1, d.x + i32(d.w) - 1);
    let y1 = min(y0 + 1, d.y + i32(d.h) - 1);
    let a = src_colour(0u, x0, y0);
    let b = src_colour(0u, x0, y1);
    let top = a + (src_colour(0u, x1, y0) - a) * f.x;
    let bottom = b + (src_colour(0u, x1, y1) - b) * f.x;
    return top + (bottom - top) * f.y;
}

fn body(i: u32, x: i32, y: i32) {
    let d = src_desc(0u);
    let here = vec2<f32>(f32(x - d.x), f32(y - d.y));
    var sum = vec3<f32>(0.0, 0.0, 0.0);
    for (var k = 0u; k < light_rays_taps(); k++) {
        sum += tap(here - light_rays_step() * f32(k));
    }
    put_rgb(i, screened(src_colour(0u, x, y), sum / f32(light_rays_taps()) * light_rays_strength()));
    put_alpha(i, src_alpha(0u, x, y));
}
