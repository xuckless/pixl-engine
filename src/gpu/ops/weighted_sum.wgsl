
// `frame_blend::blend_images` in f32: stage 0 clears the scratch (r·a, g·a,
// b·a, a, each times the weight), stage 1 adds source 0 at `weight`, stage 2
// divides out: alpha Σw·a / Σw, colour Σw·a·C / Σw·a (0 where nothing
// covers).
fn body(i: u32, x: i32, y: i32) {
    let o = i * 4u;
    switch weighted_sum_stage() {
        case 0u: {
            tmp[o] = 0.0;
            tmp[o + 1u] = 0.0;
            tmp[o + 2u] = 0.0;
            tmp[o + 3u] = 0.0;
        }
        case 1u: {
            let w = weighted_sum_weight();
            let a = src_alpha(0u, x, y);
            let c = src_rgb(0u, x, y);
            tmp[o] += w * a * c.x;
            tmp[o + 1u] += w * a * c.y;
            tmp[o + 2u] += w * a * c.z;
            tmp[o + 3u] += w * a;
        }
        default: {
            let wa = tmp[o + 3u];
            var c = vec3<f32>(0.0, 0.0, 0.0);
            if (wa > 0.0) {
                c = vec3<f32>(tmp[o], tmp[o + 1u], tmp[o + 2u]) / wa;
            }
            put_rgb(i, c);
            put_alpha(i, wa / weighted_sum_weight_total());
        }
    }
}
