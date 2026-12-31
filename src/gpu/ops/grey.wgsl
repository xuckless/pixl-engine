// A plane, or a grey image, as an image: its one sample in every channel.
fn body(i: u32, x: i32, y: i32) {
    let v = src_sample(0u, x, y, 0u);
    put_rgb(i, vec3<f32>(v, v, v));
    put_alpha(i, src_alpha(0u, x, y));
}
