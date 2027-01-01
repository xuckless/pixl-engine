//! `ds.wgsl` in Rust f32, `fma` as `mul_add`: a kernel's double-single
//! arithmetic checked on the CPU, without a GPU (item 83).

fn two_sum(a: f32, b: f32) -> [f32; 2] {
    let s = a + b;
    let bb = s - a;
    [s, (a - (s - bb)) + (b - bb)]
}

fn quick_two_sum(a: f32, b: f32) -> [f32; 2] {
    let s = a + b;
    [s, b - (s - a)]
}

pub(crate) fn add(a: [f32; 2], b: [f32; 2]) -> [f32; 2] {
    let s = two_sum(a[0], b[0]);
    let t = two_sum(a[1], b[1]);
    let u = quick_two_sum(s[0], s[1] + t[0]);
    quick_two_sum(u[0], u[1] + t[1])
}

pub(crate) fn mul(a: [f32; 2], b: [f32; 2]) -> [f32; 2] {
    let hi = a[0] * b[0];
    let err = a[0].mul_add(b[0], -hi);
    quick_two_sum(hi, err + (a[0] * b[1] + a[1] * b[0]))
}
