// `Framing` (`FramingPlan::apply`): the kept rectangle's pixel (`ox, oy`
// its origin on the canvas) turned back by the rotation (cos, sin, centre)
// when `rot_on`, then through H⁻¹ (`inv`) when `inv_on`; a point behind the
// horizon reads the canvas's centre. The minification is the map's central
// difference half a pixel either side (1 with no transform; unbounded when
// a neighbour is behind the horizon). Under `Outside::Transparent`
// (`transparent`) the alpha is scaled by how far the point lies inside the
// canvas (`0.5 − outside_by`, held to 0..=1; 0 behind the horizon).
fn framing_source(q: vec2<f32>) -> vec3<f32> {
    var p = q;
    if (framing_rot_on() == 1u) {
        let cs = framing_rot(0u);
        let sn = framing_rot(1u);
        let d = q - vec2<f32>(framing_rot(2u), framing_rot(3u));
        p = vec2<f32>(framing_rot(2u) + d.x * cs + d.y * sn, framing_rot(3u) - d.x * sn + d.y * cs);
    }
    if (framing_inv_on() == 0u) {
        return vec3<f32>(p, 1.0);
    }
    let r2 = framing_inv(2u);
    let w = r2.x * p.x + r2.y * p.y + r2.z;
    if (w <= 1e-12) {
        return vec3<f32>(0.0, 0.0, 0.0);
    }
    let r0 = framing_inv(0u);
    let r1 = framing_inv(1u);
    return vec3<f32>((r0.x * p.x + r0.y * p.y + r0.z) / w, (r1.x * p.x + r1.y * p.y + r1.z) / w, 1.0);
}

fn framing_q(x: i32, y: i32) -> vec2<f32> {
    return vec2<f32>(f32(x + framing_ox()) + 0.5, f32(y + framing_oy()) + 0.5);
}

fn map(x: i32, y: i32, c: u32) -> vec4<f32> {
    let q = framing_q(x, y);
    let s = framing_source(q);
    var p = framing_centre();
    if (s.z == 1.0) {
        p = s.xy;
    }
    if (framing_inv_on() == 0u) {
        return vec4<f32>(p, 1.0, 1.0);
    }
    let xp = framing_source(q + vec2<f32>(0.5, 0.0));
    let xm = framing_source(q - vec2<f32>(0.5, 0.0));
    let yp = framing_source(q + vec2<f32>(0.0, 0.5));
    let ym = framing_source(q - vec2<f32>(0.0, 0.5));
    if (xp.z == 0.0 || xm.z == 0.0 || yp.z == 0.0 || ym.z == 0.0) {
        return vec4<f32>(p, 1e30, 1e30);
    }
    let sx = length(vec2<f32>(xp.x - xm.x, yp.x - ym.x));
    let sy = length(vec2<f32>(xp.y - xm.y, yp.y - ym.y));
    return vec4<f32>(p, sx, sy);
}

fn post_alpha(x: i32, y: i32, a: f32) -> f32 {
    if (framing_transparent() == 0u) {
        return a;
    }
    let s = framing_source(framing_q(x, y));
    if (s.z == 0.0) {
        return 0.0;
    }
    let canvas = framing_canvas();
    let out = max(max(-s.x, s.x - canvas.x), max(-s.y, s.y - canvas.y));
    return a * clamp(0.5 - out, 0.0, 1.0);
}
