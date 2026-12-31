// grade_run's `apply_cdl`.
fn cdl(i: u32) {
    var c = pixel;
    let slope = cdl_slope();
    let offset = cdl_offset();
    let power = cdl_power();
    for (var k = 0u; k < 3u; k++) {
        var v = max(c[k] * slope[k] + offset[k], 0.0);
        if (power[k] != 1.0) {
            v = pow0(v, power[k]);
        }
        c[k] = v;
    }
    if (cdl_saturation() != 1.0) {
        c = chroma(c, weighed(c, cdl_luma()), cdl_saturation());
    }
    pixel = c;
}
