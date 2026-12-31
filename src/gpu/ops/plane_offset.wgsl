// `PlaneOffset`: the plane shifted by `d` (device pixels), bilinear, 0
// outside the plane.
fn map(x: i32, y: i32, c: u32) -> vec4<f32> {
    let d = plane_offset_d();
    return vec4<f32>(f32(x) - d.x, f32(y) - d.y, 1.0, 1.0);
}

fn post_alpha(x: i32, y: i32, a: f32) -> f32 {
    return a;
}
