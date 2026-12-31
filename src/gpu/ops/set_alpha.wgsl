// `SetAlpha`: source 0's colour, the plane on source 1 for its alpha, or
// opaque where there is none.
fn body(i: u32, x: i32, y: i32) {
    let ch = max(out_desc().ch, 1u);
    for (var c = 0u; c < ch; c++) {
        put(i, c, src_sample(0u, x, y, c));
    }
    put_alpha(i, select(1.0, src_sample(1u, x, y, 0u), src_desc(1u).bound == 1u));
}
