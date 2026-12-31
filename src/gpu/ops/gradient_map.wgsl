// grade_run's `apply_gradient_map` (its `gradient_at`).
fn gradient_map(i: u32) {
    let l = clamp(weighed(pixel, gradient_map_luma()), 0.0, 1.0);
    let n = gradient_map_count();
    let stop = gradient_map_stops_at();
    var c = vec3<f32>(word(stop + 4u * (n - 1u) + 1u), word(stop + 4u * (n - 1u) + 2u), word(stop + 4u * (n - 1u) + 3u));
    if (l <= word(stop)) {
        c = vec3<f32>(word(stop + 1u), word(stop + 2u), word(stop + 3u));
    } else {
        for (var k = 1u; k < n; k++) {
            let a = stop + 4u * (k - 1u);
            let b = a + 4u;
            if (l <= word(b)) {
                let t = (l - word(a)) / (word(b) - word(a));
                let ca = vec3<f32>(word(a + 1u), word(a + 2u), word(a + 3u));
                let cb = vec3<f32>(word(b + 1u), word(b + 2u), word(b + 3u));
                c = ca + t * (cb - ca);
                break;
            }
        }
    }
    pixel = c;
}
