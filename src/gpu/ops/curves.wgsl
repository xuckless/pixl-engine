// grade_run's `apply_curves`: the present curves (bits of `curves_on`) in
// order, the refine through `luminance_move` (REFINE_FLOOR 1e-6), the hue
// and saturation curves keyed once on the in-gamut colour.
fn curves(i: u32) {
    let on = curves_on();
    var at: array<u32, 9>;
    var next = curves_splines_at();
    for (var k = 0u; k < 9u; k++) {
        at[k] = next;
        if ((on & (1u << k)) != 0u) {
            next = next + 1u + 3u * p[next];
        }
    }
    let w = curves_luma();
    var c = pixel;
    if ((on & 1u) != 0u) {
        let pc = vec3<f32>(spline(c.x, at[0]), spline(c.y, at[0]), spline(c.z, at[0]));
        let y = weighed(c, w);
        if (curves_refine_on() == 1u && y > 0.0) {
            let f0 = spline(0.0, at[0]);
            let held = max(y, 1e-6);
            let k = (spline(held, at[0]) - f0) / held;
            let lr = vec3<f32>(f0, f0, f0) + c * k;
            c = lr + curves_refine() * (pc - lr);
        } else {
            c = pc;
        }
    }
    for (var k = 0u; k < 3u; k++) {
        if ((on & (2u << k)) != 0u) {
            c[k] = spline(c[k], at[1u + k]);
        }
    }
    if ((on & 16u) != 0u) {
        let l = weighed(c, w);
        c = chroma(c, l, spline(l, at[4]));
    }
    if ((on & 480u) != 0u) {
        let hsv = rgb_to_hsv(in_gamut(c));
        if (hsv.y > 0.0) {
            let hue = hsv.x / 360.0;
            if ((on & 32u) != 0u) {
                c = chroma(c, weighed(c, w), spline(hue, at[5]));
            }
            if ((on & 64u) != 0u) {
                c = chroma(c, weighed(c, w), spline(hsv.y, at[6]));
            }
            if ((on & 128u) != 0u) {
                let shift = spline(hue, at[7]);
                let seen = in_gamut(c);
                let now = rgb_to_hsv(seen);
                let below = c - seen;
                c = hsv_to_rgb(now.x + shift, now.y, now.z);
                if (any(below < vec3<f32>(0.0))) {
                    c = c + below;
                }
            }
            if ((on & 256u) != 0u) {
                let stops = spline(hue, at[8]) * ramp(0.0, HSL_SATURATION_RAMP, hsv.y);
                if (stops != 0.0) {
                    c = c * exp2(stops);
                }
            }
        }
    }
    pixel = c;
}
