// `CornerPin` (`tracking::corner_pin`): the pixel (in the input's own
// pixels, origin `ox, oy`) through the dst → src homography `h`; a
// denominator of 0 reads outside (transparent), as an infinite point does.
fn map(x: i32, y: i32, c: u32) -> vec4<f32> {
    let lx = f32(x - corner_pin_ox());
    let ly = f32(y - corner_pin_oy());
    let r2 = corner_pin_h(2u);
    let w = r2.x * lx + r2.y * ly + r2.z;
    if (w == 0.0) {
        return vec4<f32>(-1e9, -1e9, 1.0, 1.0);
    }
    let r0 = corner_pin_h(0u);
    let r1 = corner_pin_h(1u);
    let sx = (r0.x * lx + r0.y * ly + r0.z) / w;
    let sy = (r1.x * lx + r1.y * ly + r1.z) / w;
    return vec4<f32>(sx + f32(corner_pin_ox()), sy + f32(corner_pin_oy()), 1.0, 1.0);
}

fn post_alpha(x: i32, y: i32, a: f32) -> f32 {
    return a;
}
