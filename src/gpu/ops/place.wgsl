// `Place` (`PlaneMap::place` through `warp_image`): each output pixel's
// centre mapped back through H⁻¹ (`inv`); a point at or behind the eye, or
// whose depth `depth · (u, v, 1)` lies outside `clip` (when `clip_on`), reads
// far outside the image (transparent). The minification per source axis is
// the map's step over one output pixel, `‖∂u‖` and `‖∂v‖` (`source_at`),
// taken as the exact difference of the two quotients.
fn place_point(px: f32, py: f32) -> vec3<f32> {
    let r2 = place_inv(2u);
    let w = r2.x * px + r2.y * py + r2.z;
    if (w <= 1e-12) {
        return vec3<f32>(0.0, 0.0, 0.0);
    }
    let r0 = place_inv(0u);
    let r1 = place_inv(1u);
    return vec3<f32>((r0.x * px + r0.y * py + r0.z) / w, (r1.x * px + r1.y * py + r1.z) / w, w);
}

// The change of N/w when x moves by one (`along` 0) or y does (1).
fn place_step(px: f32, py: f32, along: u32) -> vec2<f32> {
    let r0 = place_inv(0u);
    let r1 = place_inv(1u);
    let r2 = place_inv(2u);
    let w0 = r2.x * px + r2.y * py + r2.z;
    let nu = r0.x * px + r0.y * py + r0.z;
    let nv = r1.x * px + r1.y * py + r1.z;
    var du = r0.x;
    var dv = r1.x;
    var dw = r2.x;
    if (along == 1u) {
        du = r0.y;
        dv = r1.y;
        dw = r2.y;
    }
    let w1 = w0 + dw;
    return vec2<f32>((du * w0 - nu * dw) / (w0 * w1), (dv * w0 - nv * dw) / (w0 * w1));
}

fn map(x: i32, y: i32, c: u32) -> vec4<f32> {
    let fx = f32(x) + 0.5;
    let fy = f32(y) + 0.5;
    let far = vec4<f32>(-1e9, -1e9, 1.0, 1.0);
    let p = place_point(fx, fy);
    if (p.z == 0.0 || place_point(fx + 1.0, fy).z == 0.0 || place_point(fx, fy + 1.0).z == 0.0) {
        return far;
    }
    if (place_clip_on() == 1u) {
        let dp = place_depth();
        let d = dp.x * p.x + dp.y * p.y + dp.z;
        let clip = place_clip();
        if (!(d >= clip.x && d <= clip.y)) {
            return far;
        }
    }
    let sx = place_step(fx, fy, 0u);
    let sy = place_step(fx, fy, 1u);
    return vec4<f32>(p.x, p.y, length(vec2<f32>(sx.x, sy.x)), length(vec2<f32>(sx.y, sy.y)));
}

fn post_alpha(x: i32, y: i32, a: f32) -> f32 {
    return a;
}
