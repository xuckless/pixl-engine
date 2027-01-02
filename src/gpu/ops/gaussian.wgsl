
// `PlaneBlur`'s Gaussian: the CPU's table of weights, taps outside the plane
// 0. A weight stays one: f32 can round a sum of 1s past 1.
fn reach() -> i32 {
    return gaussian_radius();
}

fn weight(j: i32) -> f32 {
    return gaussian_weights(u32(j + gaussian_radius()));
}

fn norm(i: i32, len: i32, axis: u32) -> f32 {
    return 1.0;
}

fn from_output() -> u32 {
    return 0u;
}

fn finish(v: f32) -> f32 {
    return min(v, gaussian_most());
}
