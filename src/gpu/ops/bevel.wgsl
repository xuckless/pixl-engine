// `PlaneBevel`: the silhouette on source 0, its blur on source 1 (0 outside
// what it holds), read held to the blur's frame.
fn height(x: i32, y: i32) -> f32 {
    return src_sample(1u, clamp(x, bevel_lo_x(), bevel_hi_x()), clamp(y, bevel_lo_y(), bevel_hi_y()), 0u);
}

fn body(i: u32, x: i32, y: i32) {
    let a = src_sample(0u, x, y, 0u);
    let g = vec2<f32>(height(x + 1, y) - height(x - 1, y), height(x, y + 1) - height(x, y - 1)) / 2.0;
    let m = length(g);
    var v = 0.0;
    if (a > 0.0 && m > 0.0) {
        let facing = -dot(g / m, bevel_light());
        if (facing * bevel_side() > 0.0) {
            v = clamp(clamp(m * bevel_scale(), 0.0, 1.0) * abs(facing) * a, 0.0, 1.0);
        }
    }
    put(i, 0u, v);
}
