
// grade_run's `apply_primary`, each step skipped at its identity as there
// (Pass 126b: below 0 the gamma curve is the identity; the hue shift turns
// the in-gamut colour and adds the part below 0 back).
fn primary(i: u32) {
    var c = pixel;
    let lifts = primary_lift();
    let gains = primary_gain();
    let gammas = primary_gamma();
    let inverse = primary_inverse_gamma();
    for (var k = 0u; k < 3u; k++) {
        var v = c[k];
        if (primary_exposure() != 0.0) {
            v = v * primary_exposure_gain();
        }
        let lift = lifts[k];
        let gain = gains[k];
        if (lift != 0.0 || gain != 1.0) {
            v = lift + v * (gain - lift);
        }
        if (gammas[k] != 1.0 && v >= 0.0) {
            v = select(pow(v, inverse[k]), 0.0, v == 0.0);
        }
        let contrast = primary_contrast();
        if (contrast != 1.0) {
            v = primary_pivot() + (v - primary_pivot()) * contrast;
        }
        c[k] = v;
    }
    let saturation = primary_saturation();
    if (saturation != 1.0) {
        let l = dot(primary_luma(), c);
        c = vec3<f32>(l, l, l) + (c - vec3<f32>(l, l, l)) * saturation;
    }
    if (primary_hue_on() == 1u) {
        let seen = in_gamut(c);
        let below = c - seen;
        let hsv = rgb_to_hsv(seen);
        c = hsv_to_rgb(hsv.x + primary_hue_shift(), hsv.y, hsv.z);
        if (any(below < vec3<f32>(0.0, 0.0, 0.0))) {
            c = c + below;
        }
    }
    pixel = c;
}
