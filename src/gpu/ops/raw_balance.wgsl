
// `bands::mosaic_step`'s defect repair, then its white balance: src0 the
// scaled mosaic, dst the mosaic. A photosite more than half of full scale
// from the median of its same-colour neighbours and from every one of them
// takes that median. `then`: 0 leaves the sensor's own scale (the repair pass,
// which the chroma and the Diffused field read), 1 balances, 2 balances and
// clamps at 1 (both at radius 0: no second repair).
// Counts: flags[0] the photosites at clip, [1] the clamped, [2] the repaired.
const DEFECT_DEVIATION: f32 = 0.5;

// `f32::total_cmp`'s order as an integer.
fn order_key(v: f32) -> i32 {
    let bits = bitcast<i32>(v);
    return bits ^ i32(u32(bits >> 31u) >> 1u);
}

fn repaired(row: i32, col: i32, v: f32) -> f32 {
    let r = raw_balance_radius();
    let c = colour(row, col);
    var near: array<f32, 48>;
    var n = 0u;
    var apart = 3.0e38;
    for (var y = max(row - r, 0); y <= min(row + r, i32(mosaic_h()) - 1); y++) {
        for (var x = max(col - r, 0); x <= min(col + r, i32(mosaic_w()) - 1); x++) {
            if ((y == row && x == col) || colour(y, x) != c || n >= 48u) {
                continue;
            }
            near[n] = photosite(y, x);
            apart = min(apart, abs(v - near[n]));
            n += 1u;
        }
    }
    if (n < 3u || !(apart > DEFECT_DEVIATION)) {
        return v;
    }
    // The (n - 1) / 2-th by value: the one with that many before it.
    for (var a = 0u; a < n; a++) {
        let key = order_key(near[a]);
        var before = 0u;
        for (var b = 0u; b < n; b++) {
            let other = order_key(near[b]);
            before += u32(other < key || (other == key && b < a));
        }
        if (before == (n - 1u) / 2u) {
            if (abs(v - near[a]) > DEFECT_DEVIATION) {
                atomicAdd(&flags[2], 1u);
                return near[a];
            }
            return v;
        }
    }
    return v;
}

fn kernel(i: u32) {
    let row = i32(i / mosaic_w());
    let col = i32(i % mosaic_w());
    var v = repaired(row, col, photosite(row, col));
    if (raw_balance_then() > 0u) {
        if (v >= 1.0) {
            atomicAdd(&flags[0], 1u);
        }
        v *= mosaic_gains()[colour(row, col)];
        if (raw_balance_then() == 2u && v > 1.0) {
            v = 1.0;
            atomicAdd(&flags[1], 1u);
        }
    }
    dst[i] = v;
}
