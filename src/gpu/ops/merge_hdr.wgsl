// `multi::merge_linear`: pass 0 clears the scratch's sums (three weighted
// radiances, three weights a pixel), 1 adds source 0's frame at its shift,
// 2 divides. A sample outside the frame reads 0, whose weight is 0.
fn hdr_weight(v: f32) -> f32 {
    if (v <= 0.0 || v >= 1.0) {
        return 0.0;
    }
    let z = pow(v, 1.0 / 2.2);
    return z * (1.0 - z);
}

fn body(i: u32, x: i32, y: i32) {
    let c = src_rgb(0u, x - merge_hdr_shift_x(), y - merge_hdr_shift_y());
    var v = vec3<f32>(0.0, 0.0, 0.0);
    for (var k = 0u; k < 3u; k++) {
        let at = 6u * i + k;
        switch merge_hdr_pass() {
            case 0u: {
                tmp[at] = 0.0;
                tmp[at + 3u] = 0.0;
            }
            case 1u: {
                let w = hdr_weight(c[k]);
                tmp[at] += w * (c[k] * merge_hdr_inverse_exposure());
                tmp[at + 3u] += w;
            }
            default: {
                if (tmp[at + 3u] > 0.0) {
                    v[k] = tmp[at] / tmp[at + 3u];
                }
            }
        }
    }
    if (merge_hdr_pass() == 2u) {
        put_rgb(i, v);
    }
}
