// grade_run's `apply_threshold`.
fn threshold(i: u32) {
    let v = select(0.0, 1.0, weighed(pixel, threshold_luma()) >= threshold_level());
    pixel = vec3<f32>(v, v, v);
}
