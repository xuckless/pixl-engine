// A lens's gains beside its warp: the pixel into the planes a flat field
// gains (`into`), times source 1's factor when bound (one a pixel, or one a
// channel), out of them (`back`, the planes the warp places apart), times
// the vignetting at the pixel's canvas point.
fn lens_vignetting(q: vec2<f32>) -> f32 {
    let u = (q - vec2<f32>(lens_gain_vignetting(2u), lens_gain_vignetting(3u)))
        / vec2<f32>(lens_gain_vignetting(4u), lens_gain_vignetting(5u));
    let r2 = dot(u, u);
    var g = 0.0;
    var power = r2;
    for (var k = 0u; k < lens_gain_terms(); k++) {
        g += lens_gain_k(k) * power;
        power *= r2;
    }
    g = 1.0 + lens_gain_vignetting(1u) * g;
    return select(g, 1.0 / g, lens_gain_vignetting(0u) == 1.0);
}

fn body(i: u32, x: i32, y: i32) {
    let sx = x + lens_gain_ox();
    let sy = y + lens_gain_oy();
    var c = src_rgb(0u, sx, sy);
    if (lens_gain_moved() == 1u) {
        c = vec3<f32>(dot(lens_gain_into(0u), c), dot(lens_gain_into(1u), c), dot(lens_gain_into(2u), c));
    }
    let flat = src_desc(1u);
    if (flat.bound == 1u) {
        if (flat.ch == 3u) {
            c *= src_rgb(1u, sx, sy);
        } else {
            c *= src_sample(1u, sx, sy, 0u);
        }
    }
    if (lens_gain_moved() == 1u) {
        c = vec3<f32>(dot(lens_gain_back(0u), c), dot(lens_gain_back(1u), c), dot(lens_gain_back(2u), c));
    }
    if (lens_gain_terms() > 0u) {
        let q = vec2<f32>(f32(x + lens_gain_cx()) + 0.5, f32(y + lens_gain_cy()) + 0.5);
        c *= lens_vignetting(q);
    }
    put_rgb(i, c);
    put_alpha(i, src_alpha(0u, sx, sy));
}
