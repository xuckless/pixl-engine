
// Plane algebra and shaping, per sample (planes/*.rs; `MaskMode::combine`):
// 0 Add m + c − m·c, 1 Subtract m·(1 − c), 2 Intersect m·c (m source 0, c
// source 1); 3 invert 1 − m; 4 opacity m·amount; 5 contrast at t = amount
// (`mask_raster::contrast`: ½ + (m − ½)/(1 − t) clamped to 0..=1; at t ≥ 1
// a threshold at ½; at t ≤ 0 the plane); 6 held to 0..=1; 7 one less that;
// 8 ½ + (m − ½)·amount held to 0..=1 (`mask_raster::smooth`'s last step);
// 9 the curve through the amount + 1 values of source 1 (`PlaneCurve`).
fn body(i: u32, x: i32, y: i32) {
    let m = src_sample(0u, x, y, 0u);
    let operation = plane_algebra_operation();
    let k = plane_algebra_amount();
    if (operation == 9u) {
        let spot = clamp(m, 0.0, 1.0) * k;
        let j = min(u32(spot), u32(k) - 1u);
        let low = bitcast<f32>(src_word(1u, j));
        let high = bitcast<f32>(src_word(1u, j + 1u));
        put(i, 0u, low + (high - low) * (spot - f32(j)));
        return;
    }
    let c = src_sample(1u, x, y, 0u);
    var v = m;
    switch operation {
        case 0u: {
            v = m + c - m * c;
        }
        case 1u: {
            v = m * (1.0 - c);
        }
        case 2u: {
            v = m * c;
        }
        case 3u: {
            v = 1.0 - m;
        }
        case 4u: {
            v = m * k;
        }
        case 6u: {
            v = clamp(m, 0.0, 1.0);
        }
        case 7u: {
            v = 1.0 - clamp(m, 0.0, 1.0);
        }
        case 8u: {
            v = clamp(0.5 + (m - 0.5) * k, 0.0, 1.0);
        }
        default: {
            if (k >= 1.0) {
                v = select(select(0.5, 0.0, m < 0.5), 1.0, m > 0.5);
            } else if (k > 0.0) {
                v = clamp(0.5 + (m - 0.5) * (1.0 / (1.0 - k)), 0.0, 1.0);
            }
        }
    }
    put(i, 0u, v);
}
