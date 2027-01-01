// A placement (`PlaneMap::place` through `warp_image`), shared by `Place` and
// the stamps: each output pixel's centre mapped back through H⁻¹ (the rows
// `r0..r2`); a point at or behind the eye, or whose depth `depth · (u, v, 1)`
// lies outside `clip` (when `clip_on`), reads far outside the image
// (transparent). The minification per source axis is the map's step over one
// output pixel, `‖∂u‖` and `‖∂v‖` (`source_at`), taken as the exact
// difference of the two quotients.
struct PlaneMap {
    r0: vec3<f32>,
    r1: vec3<f32>,
    r2: vec3<f32>,
    depth: vec3<f32>,
    clip_on: u32,
    clip: vec2<f32>,
}

fn place_point(m: PlaneMap, px: f32, py: f32) -> vec3<f32> {
    let w = m.r2.x * px + m.r2.y * py + m.r2.z;
    if (w <= 1e-12) {
        return vec3<f32>(0.0, 0.0, 0.0);
    }
    return vec3<f32>((m.r0.x * px + m.r0.y * py + m.r0.z) / w, (m.r1.x * px + m.r1.y * py + m.r1.z) / w, w);
}

// The change of N/w when x moves by one (`along` 0) or y does (1).
fn place_step(m: PlaneMap, px: f32, py: f32, along: u32) -> vec2<f32> {
    let w0 = m.r2.x * px + m.r2.y * py + m.r2.z;
    let nu = m.r0.x * px + m.r0.y * py + m.r0.z;
    let nv = m.r1.x * px + m.r1.y * py + m.r1.z;
    var du = m.r0.x;
    var dv = m.r1.x;
    var dw = m.r2.x;
    if (along == 1u) {
        du = m.r0.y;
        dv = m.r1.y;
        dw = m.r2.y;
    }
    let w1 = w0 + dw;
    return vec2<f32>((du * w0 - nu * dw) / (w0 * w1), (dv * w0 - nv * dw) / (w0 * w1));
}

// Canvas pixel (x, y)'s source point and minification.
fn place_at(m: PlaneMap, x: i32, y: i32) -> vec4<f32> {
    let fx = f32(x) + 0.5;
    let fy = f32(y) + 0.5;
    let far = vec4<f32>(-1e9, -1e9, 1.0, 1.0);
    let p = place_point(m, fx, fy);
    if (p.z == 0.0 || place_point(m, fx + 1.0, fy).z == 0.0 || place_point(m, fx, fy + 1.0).z == 0.0) {
        return far;
    }
    if (m.clip_on == 1u) {
        let d = m.depth.x * p.x + m.depth.y * p.y + m.depth.z;
        if (!(d >= m.clip.x && d <= m.clip.y)) {
            return far;
        }
    }
    let sx = place_step(m, fx, fy, 0u);
    let sy = place_step(m, fx, fy, 1u);
    return vec4<f32>(p.x, p.y, length(vec2<f32>(sx.x, sy.x)), length(vec2<f32>(sx.y, sy.y)));
}
