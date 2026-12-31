// `SceneRender`'s last step: straight colour times the exposure, and the
// brightest value it reaches (a non-negative f32's bits order as it does).
fn body(i: u32, x: i32, y: i32) {
    let a = src_alpha(0u, x, y);
    var c = src_rgb(0u, x, y);
    if (scene_resolve_premultiplied() == 1u) {
        // `resize::UNPREMULTIPLY_FLOOR`: 1 / 65535.
        c = select(vec3<f32>(0.0, 0.0, 0.0), c / a, a >= 1.5259022e-5);
    }
    c *= scene_resolve_gain();
    atomicMax(&flags[0], bitcast<u32>(max(max(c.x, max(c.y, c.z)), 0.0)));
    put_rgb(i, c);
    put_alpha(i, clamp(a * scene_resolve_opacity(), 0.0, 1.0));
}
