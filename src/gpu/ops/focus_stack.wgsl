// `FocusStack`, a frame (source 0) at a time: pass 0 its luma's Laplacian
// into the scratch; 1 that blurred 5 x 5, and where it beats the best so far
// (the scratch's second plane) the frame's pixel into dst.
fn luma(x: i32, y: i32) -> f32 {
    let d = src_desc(0u);
    let c = src_rgb(0u, clamp(x, d.x, d.x + i32(d.w) - 1), clamp(y, d.y, d.y + i32(d.h) - 1));
    if (d.ch == 3u) {
        return dot(focus_stack_luma(), c);
    }
    return c.x;
}

fn body(i: u32, x: i32, y: i32) {
    let d = out_desc();
    if (focus_stack_pass() == 0u) {
        tmp[i] = abs(4.0 * luma(x, y) - luma(x - 1, y) - luma(x + 1, y) - luma(x, y - 1) - luma(x, y + 1));
        return;
    }
    var sum = 0.0;
    for (var v = -2; v <= 2; v++) {
        for (var u = -2; u <= 2; u++) {
            let px = clamp(x + u - d.x, 0, i32(d.w) - 1);
            let py = clamp(y + v - d.y, 0, i32(d.h) - 1);
            sum += tmp[u32(py) * d.w + u32(px)];
        }
    }
    let best = d.w * d.h + i;
    if (focus_stack_first() == 1u || sum > tmp[best]) {
        tmp[best] = sum;
        put_rgb(i, src_rgb(0u, x, y));
        put_alpha(i, src_alpha(0u, x, y));
    }
}
