// AddColor: a zero addend skipped, not added (−0.0 + 0.0 is +0.0).
fn add_color(i: u32) {
    let a = add_color_add();
    let c = pixel;
    pixel = select(c, c + a, a != vec3<f32>(0.0));
}
