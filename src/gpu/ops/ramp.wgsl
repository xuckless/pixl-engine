// `RampFill`'s kernel: `ramp_parts.wgsl` over every pixel of the output.
fn ramp_stop(i: u32) -> f32 {
    return ramp_stops(i);
}

fn body(i: u32, x: i32, y: i32) {
    ramp_head = RampHead(
        ramp_row_x(),
        ramp_row_y(),
        ramp_shape(),
        ramp_spread(),
        ramp_start(),
        ramp_axis(),
        ramp_lead(),
        ramp_focus_radius(),
        ramp_growth(),
        ramp_stop_count(),
    );
    let c = ramp_at((vec2<f32>(f32(x), f32(y)) + vec2<f32>(0.5, 0.5)) / ramp_per_canvas());
    put_rgb(i, c.rgb);
    put_alpha(i, c.a);
}
