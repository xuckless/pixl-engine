// `PlaneStrokeBand`. The CPU's two-pass chamfer is the exact Manhattan
// distance, which is separable: each pass lowers a pixel's distances by its
// neighbours `stride` away along an axis (1, 2, 4 ... reach every one).
// Two distances a pixel: to the outside (source > 0.5 is inside), and to the
// inside. pass 0 the seeds from the plane (source 0); 1 a step, source 0 to
// dst; 2 the band from the distances (source 0) and the plane (source 1).
const FAR: f32 = 1.0e9;

fn body(i: u32, _x: i32, _y: i32) {
    let w = band_w();
    let h = band_h();
    let x = i32(i) % w;
    let y = i32(i) / w;
    switch band_pass() {
        case 0u: {
            let on = src_value(0u, i) > 0.5;
            dst[2u * i] = select(0.0, FAR, on);
            dst[2u * i + 1u] = select(FAR, 0.0, on);
        }
        case 1u: {
            let down = band_axis() == 1u;
            let at = select(x, y, down);
            let n = select(w, h, down);
            let s = band_stride();
            let line = 2 * s * select(1, w, down);
            for (var c = 0; c < 2; c++) {
                let k = 2 * i32(i) + c;
                var v = src_value(0u, u32(k));
                if (at - s >= 0) {
                    v = min(v, src_value(0u, u32(k - line)) + f32(s));
                }
                if (at + s < n) {
                    v = min(v, src_value(0u, u32(k + line)) + f32(s));
                }
                dst[k] = v;
            }
        }
        default: {
            var d = 0.0;
            if (src_value(1u, i) > 0.5) {
                let edge = f32(min(min(x + 1, w - x), min(y + 1, h - y)));
                d = 0.5 - min(src_value(0u, 2u * i), edge);
            } else {
                d = src_value(0u, 2u * i + 1u) - 0.5;
                if (d >= 1.0e8) {
                    dst[i] = 0.0;
                    return;
                }
            }
            var past = -min(d - band_lo(), band_hi() - d);
            if (d < band_lo()) {
                past = band_lo() - d;
            } else if (d > band_hi()) {
                past = d - band_hi();
            }
            dst[i] = clamp(0.5 - past, 0.0, 1.0);
        }
    }
}
