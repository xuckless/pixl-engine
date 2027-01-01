
// Pass 98's check of a node's output on the device: sample k is bad when it
// is not a number (exponent all ones), or, from `bounded_from` on (an
// alpha plane, a coverage plane), outside 0..=1. Reads the output buffer.
const REDUCE_RUN: u32 = 8u;

fn elements() -> u32 {
    return check_samples();
}

fn counter() -> u32 {
    return check_counter();
}

fn element(k: u32) -> u32 {
    let v = dst[k];
    let bits = bitcast<u32>(v);
    if ((bits & 0x7f800000u) == 0x7f800000u) {
        return k;
    }
    if (k >= check_bounded_from() && (v < 0.0 || v > 1.0)) {
        return k;
    }
    return 0xffffffffu;
}
