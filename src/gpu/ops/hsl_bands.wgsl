
// grade_run's `apply_hsl_bands` with `band_adjust_at` (Pass 126: decided
// on the in-gamut colour; a neutral is left as it was; the part below 0 is
// added back scaled by the luminance gain). `bands(3k + 0..3)` is band k's
// hue, saturation and luminance, red first.
fn hsl_bands(i: u32) {
    let px0 = pixel;
    let seen = in_gamut(px0);
    let hsv = rgb_to_hsv(seen);
    if (hsv.y <= 0.0) {
        return;
    }
    let w = ramp(0.0, HSL_SATURATION_RAMP, hsv.y);
    let h = rem_euclid(hsv.x, 360.0);
    var n = 0u;
    for (var k = 0u; k < 8u; k++) {
        if (BAND_CENTRES[k] <= h) {
            n = n + 1u;
        }
    }
    let a = max(n, 1u) - 1u;
    let b = (a + 1u) % 8u;
    let c0 = BAND_CENTRES[a];
    var c1 = BAND_CENTRES[b];
    if (b == 0u) {
        c1 = 360.0;
    }
    let t = clamp((h - c0) / (c1 - c0), 0.0, 1.0);
    let hue = hsl_bands_bands(a * 3u) + (hsl_bands_bands(b * 3u) - hsl_bands_bands(a * 3u)) * t;
    let sat = hsl_bands_bands(a * 3u + 1u) + (hsl_bands_bands(b * 3u + 1u) - hsl_bands_bands(a * 3u + 1u)) * t;
    let lum = hsl_bands_bands(a * 3u + 2u) + (hsl_bands_bands(b * 3u + 2u) - hsl_bands_bands(a * 3u + 2u)) * t;
    var gain = 1.0;
    if (lum != 0.0) {
        gain = exp2(HSL_LUMINANCE_STOPS * lum * w);
    }
    let below = px0 - seen;
    var c = hsv_to_rgb(hsv.x + hue * w, hsv.y * (1.0 + sat * w), hsv.z * gain);
    if (any(below < vec3<f32>(0.0, 0.0, 0.0))) {
        c = c + gain * below;
    }
    pixel = c;
}
