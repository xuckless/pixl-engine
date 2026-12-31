// grade_run's ParametricCurve: its spline on each sample in 0..=1, the
// identity past them.
fn parametric_curve(i: u32) {
    var c = pixel;
    for (var k = 0u; k < 3u; k++) {
        if (c[k] >= 0.0 && c[k] <= 1.0) {
            c[k] = spline(c[k], parametric_curve_spline_at());
        }
    }
    pixel = c;
}
