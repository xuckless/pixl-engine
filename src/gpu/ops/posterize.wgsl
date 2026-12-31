// grade_run's `apply_posterize`.
fn posterize(i: u32) {
    let levels = posterize_levels();
    let k = min(floor(clamp(pixel, vec3<f32>(0.0), vec3<f32>(1.0)) * levels), vec3<f32>(levels - 1.0));
    pixel = k / (levels - 1.0);
}
