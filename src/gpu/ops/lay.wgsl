// A patch laid on the output: thread `i` is the patch's pixel `i`.
fn body(i: u32, _x: i32, _y: i32) {
    let patch_of = src_desc(0u);
    let x = patch_of.x + i32(i % patch_of.w);
    let y = patch_of.y + i32(i / patch_of.w);
    let on = out_desc();
    if (inside(Desc(on.x, on.y, on.w, on.h, on.ch, on.alpha, 1u), x, y)) {
        put_rgb(pixel_of(on, x, y), src_rgb(0u, x, y));
    }
}
