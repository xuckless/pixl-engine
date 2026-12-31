
// `mask_run::Gradient::at` at the pixel's centre in the frame's pixels
// (`frame_origin` the frame's canvas origin): shape 0 Linear, 1
// Bidirectional, 2 Radial (an ellipse at feather 0). `Ramp::at` clamps to
// 0..=1, then smoothstep when asked.
fn ramp_at(u: f32) -> f32 {
    let v = clamp(u, 0.0, 1.0);
    if (mask_gradient_smoothstep() == 1u) {
        return v * v * (3.0 - 2.0 * v);
    }
    return v;
}

fn body(i: u32, x: i32, y: i32) {
    let o = mask_gradient_frame_origin();
    let px = f32(x) - o.x + 0.5;
    let py = f32(y) - o.y + 0.5;
    let f = mask_gradient_from();
    let dv = mask_gradient_d();
    var v = 0.0;
    switch mask_gradient_shape() {
        case 0u: {
            let t = ((px - f.x) * dv.x + (py - f.y) * dv.y) / mask_gradient_dd();
            v = ramp_at(1.0 - t);
        }
        case 1u: {
            let s = ((px - f.x) * dv.x + (py - f.y) * dv.y) / mask_gradient_dd();
            let k = mask_gradient_k();
            v = ramp_at(select((1.0 - s) / (1.0 - k), s / k, s <= k));
        }
        default: {
            let c = mask_gradient_centre();
            let sc = mask_gradient_sin_cos();
            let r = mask_gradient_radii();
            let vx = px - c.x;
            let vy = py - c.y;
            let xr = vx * sc.y + vy * sc.x;
            let yr = -vx * sc.x + vy * sc.y;
            let dist = sqrt((xr / r.x) * (xr / r.x) + (yr / r.y) * (yr / r.y));
            let feather = mask_gradient_feather();
            if (feather == 0.0) {
                v = select(0.0, 1.0, dist <= 1.0);
            } else {
                v = ramp_at((1.0 - dist) / feather);
            }
        }
    }
    put(i, 0u, v);
}
