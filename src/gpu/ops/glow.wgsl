// `Glow`: the blur (source 1), tinted, screened over the picture.
fn body(i: u32, x: i32, y: i32) {
    let b = src_colour(1u, x, y);
    var tint = b * glow_colour();
    if (glow_tinted() == 0u) {
        let l = dot(glow_luma(), b);
        tint = vec3<f32>(l, l, l);
    }
    put_rgb(i, screened(src_colour(0u, x, y), tint * glow_strength()));
    put_alpha(i, src_alpha(0u, x, y));
}
