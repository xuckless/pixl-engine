// `LensFlare`: source 1 holds four words a ghost (its centre in the frame,
// its radius squared, its gain before the light's luma).
fn body(i: u32, x: i32, y: i32) {
    let light = max(dot(lens_flare_luma(), src_colour(0u, lens_flare_light_x(), lens_flare_light_y())), 0.0);
    let here = vec2<f32>(f32(x - lens_flare_frame_x()) + 0.5, f32(y - lens_flare_frame_y()) + 0.5);
    var c = src_colour(0u, x, y);
    for (var k = 0u; k < lens_flare_ghosts(); k++) {
        let d = here - vec2<f32>(src_value(1u, 4u * k), src_value(1u, 4u * k + 1u));
        let q = dot(d, d) / src_value(1u, 4u * k + 2u);
        if (q < 1.0) {
            let add = src_value(1u, 4u * k + 3u) * light * (1.0 - q) * (1.0 - q);
            c += vec3<f32>(add, add, add);
        }
    }
    put_rgb(i, c);
    put_alpha(i, src_alpha(0u, x, y));
}
