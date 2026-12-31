// `LumaPrimary::transfer`.
fn luma_transfer(v: f32) -> f32 {
    var x = v;
    let lift = luma_primary_lift();
    let gain = luma_primary_gain();
    if (lift != 0.0 || gain != 1.0) {
        x = lift + x * (gain - lift);
    }
    if (luma_primary_gamma() != 1.0 && x >= 0.0) {
        x = pow0(x, luma_primary_inv_gamma());
    }
    return x;
}

// grade_run's `apply_luma_primary`: per channel, or through
// `luminance_move` (REFINE_FLOOR 1e-6) when `mix` is not 0.
fn luma_primary(i: u32) {
    let c = pixel;
    let pc = vec3<f32>(luma_transfer(c.x), luma_transfer(c.y), luma_transfer(c.z));
    let y = weighed(c, luma_primary_luma());
    if (luma_primary_mix() == 0.0 || y <= 0.0) {
        pixel = pc;
        return;
    }
    let f0 = luma_transfer(0.0);
    let held = max(y, 1e-6);
    let k = (luma_transfer(held) - f0) / held;
    let lr = vec3<f32>(f0, f0, f0) + c * k;
    pixel = lr + (1.0 - luma_primary_mix()) * (pc - lr);
}
