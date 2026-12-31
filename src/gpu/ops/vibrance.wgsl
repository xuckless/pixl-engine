// grade_run's `apply_vibrance` (its `skin_weight`).
fn vibrance(i: u32) {
    let c = pixel;
    let hsv = rgb_to_hsv(in_gamut(c));
    if (hsv.y <= 0.0) {
        return;
    }
    let skin = ramp(5.0, 30.0, hsv.x) * (1.0 - ramp(30.0, 55.0, hsv.x));
    let boost = vibrance_amount() * (1.0 - hsv.y) * (1.0 - vibrance_skin() * skin);
    pixel = chroma(c, weighed(c, vibrance_luma()), 1.0 + boost);
}
