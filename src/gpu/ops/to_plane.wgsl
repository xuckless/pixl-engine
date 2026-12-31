
// A picture as a coverage plane: its alpha (`AlphaToPlane`), or its luma
// times its alpha clamped to 0..=1 (`LumaToPlane`), `encode` first
// (`EncodedLumaToPlane`; the other two move nothing).
fn body(i: u32, x: i32, y: i32) {
    let a = src_alpha(0u, x, y);
    if (to_plane_luma_on() == 1u) {
        let c = move_through(src_rgb(0u, x, y), to_plane_encode());
        put(i, 0u, clamp(dot(to_plane_luma(), c) * a, 0.0, 1.0));
    } else {
        put(i, 0u, a);
    }
}
