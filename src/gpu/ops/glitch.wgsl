// `Glitch`: source 1 holds two words a row of dst: 1 where it glitches, and
// its shift.
fn body(i: u32, x: i32, y: i32) {
    let row = 2u * (i / out_desc().w);
    let on = src1[row] == 1u;
    let w = glitch_frame_w();
    let from_left = x - glitch_frame_x() - bitcast<i32>(src1[row + 1u]);
    var c = vec3<f32>(0.0, 0.0, 0.0);
    var at = 0;
    for (var k = 0; k < 3; k++) {
        let split = select(0, (k - 1) * glitch_split(), on);
        at = glitch_frame_x() + (((from_left + split) % w) + w) % w;
        c[k] = src_colour(0u, at, y)[k];
    }
    put_rgb(i, c);
    put_alpha(i, src_alpha(0u, glitch_frame_x() + ((from_left % w) + w) % w, y));
}
