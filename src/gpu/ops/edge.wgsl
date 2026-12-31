// `detail::edge_mask`: the blurred luma's central difference between its
// steps, its neighbours mirrored at the picture's edges.

fn at(x: i32, y: i32) -> f32 {
    let d = src_desc(0u);
    return src_value(0u, u32(mirrored(y, i32(d.h))) * d.w + u32(mirrored(x, i32(d.w))));
}

fn body(i: u32, cx: i32, cy: i32) {
    let d = src_desc(0u);
    if (!inside(d, cx, cy)) {
        put(i, 0u, 0.0);
        return;
    }
    let x = cx - d.x;
    let y = cy - d.y;
    let g = 0.5 * vec2<f32>(at(x + 1, y) - at(x - 1, y), at(x, y + 1) - at(x, y - 1));
    let m = length(g);
    if (edge_high() <= edge_low()) {
        put(i, 0u, select(0.0, 1.0, m >= edge_low()));
        return;
    }
    let t = clamp((m - edge_low()) / (edge_high() - edge_low()), 0.0, 1.0);
    put(i, 0u, t * t * (3.0 - 2.0 * t));
}
