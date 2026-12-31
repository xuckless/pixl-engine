// grade_run's `apply_levels`.
fn levels(i: u32) {
    var c = pixel;
    for (var k = 0u; k < 3u; k++) {
        let t = clamp((c[k] - levels_black()) / levels_range(), 0.0, 1.0);
        c[k] = pow0(t, levels_inv_gamma());
    }
    pixel = c;
}
