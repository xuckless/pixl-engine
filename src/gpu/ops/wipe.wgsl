// A clip's picture behind the edge that wipes it (`sequence::Motion::Wipe`):
// its alpha times how far a pixel's centre is behind `edge` along `way`, in
// ramps of `soft` pixels.
fn body(i: u32, x: i32, y: i32) {
    let along = dot(vec2<f32>(f32(x) + 0.5, f32(y) + 0.5), wipe_way());
    let shown = clamp((wipe_edge() - along) / wipe_soft(), 0.0, 1.0);
    for (var c = 0u; c < max(out_desc().ch, 1u); c++) {
        put(i, c, src_sample(0u, x, y, c));
    }
    put_alpha(i, src_alpha(0u, x, y) * shown);
}
