
// `PlaneBlur`'s Gaussian: taps exp(−j²/2σ²) over their total (the host's
// f64 sum), taps outside the plane 0. A weight
// stays one: f32 can round a sum of 1s past 1.
fn reach() -> i32 {
    return gaussian_radius();
}

fn weight(j: i32) -> f32 {
    let jf = f32(j);
    return exp(-(jf * jf) / gaussian_two_sigma_squared()) / gaussian_total();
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
