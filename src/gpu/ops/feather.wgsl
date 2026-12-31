
// One of `mask_raster::feather`'s three box passes each way, in f32 (the CPU
// sums in fixed point): 2r + 1 taps of 1, divided by the tap count, which
// leaves out the taps past a side whose rule is Extend (`tap_count`;
// `extend(0..4)` is left, right, top, bottom, 1 for Extend). The last pass
// snaps below 1e-6 to 0 and above 1 to 1.
fn reach() -> i32 {
    return feather_radius();
}

fn weight(j: i32) -> f32 {
    return 1.0;
}

fn norm(i: i32, len: i32, axis: u32) -> f32 {
    let r = feather_radius();
    var n = 2 * r + 1;
    if (feather_extend(2u * axis) == 1.0) {
        n -= max(r - i, 0);
    }
    if (feather_extend(2u * axis + 1u) == 1.0) {
        n -= max(i + r - (len - 1), 0);
    }
    return 1.0 / f32(n);
}

fn from_output() -> u32 {
    return feather_from_output();
}

fn finish(v: f32) -> f32 {
    if (feather_last() == 1u) {
        if (v < 1e-6) {
            return 0.0;
        }
        return min(v, 1.0);
    }
    return v;
}
