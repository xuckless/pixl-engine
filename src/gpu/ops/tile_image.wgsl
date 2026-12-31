// `TileImage`: every copy of the cell (source 0) that reaches a pixel,
// resampled and laid over the ones before, `j` and then `i` rising.
// `back` holds the inverse of the two steps, a row after the other.

// The cell at `at` (canvas pixels of the cell), premultiplied, as
// `warp::PointSampler` reads it: `gather_kernel_group` with no minification.
fn cell_at(at: vec2<f32>) -> vec4<f32> {
    let d = src_desc(0u);
    // A pixel past the cell is clear, and no tap reads farther.
    let lo = vec2<i32>(d.x - 1, d.y - 1);
    let hi = vec2<i32>(d.x + i32(d.w), d.y + i32(d.h));
    if (tile_image_kernel() == 0u) {
        let k = clamp(vec2<i32>(floor(at)), lo, hi);
        let a = src_alpha(0u, k.x, k.y);
        return vec4<f32>(src_rgb(0u, k.x, k.y) * a, a);
    }
    var wx: array<f32, 48>;
    var wy: array<f32, 48>;
    let ax = gather_axis(tile_image_kernel(), at.x - 0.5, 1.0, &wx);
    let ay = gather_axis(tile_image_kernel(), at.y - 0.5, 1.0, &wy);
    var sum = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    for (var ty = 0; ty < ay.n; ty++) {
        let y = clamp(ay.first + ty, lo.y, hi.y);
        var line = vec4<f32>(0.0, 0.0, 0.0, 0.0);
        for (var tx = 0; tx < ax.n; tx++) {
            let x = clamp(ax.first + tx, lo.x, hi.x);
            let a = src_alpha(0u, x, y);
            line += wx[tx] * vec4<f32>(src_rgb(0u, x, y) * a, a);
        }
        sum += wy[ty] * line;
    }
    // Straight, as a placed copy is, then over the pile by its held alpha.
    let a = clamp(sum.w, 0.0, 1.0);
    if (sum.w < GATHER_UNPREMULTIPLY_FLOOR) {
        return vec4<f32>(0.0, 0.0, 0.0, a);
    }
    return vec4<f32>(sum.xyz / sum.w * a, a);
}

fn body(i: u32, x: i32, y: i32) {
    let d = src_desc(0u);
    let p = vec2<f32>(f32(x) + 0.5, f32(y) + 0.5) - tile_image_origin();
    let grow = tile_image_margin();
    let low = p - vec2<f32>(f32(d.x + i32(d.w)), f32(d.y + i32(d.h))) - grow;
    let high = p - vec2<f32>(f32(d.x), f32(d.y)) + grow;
    var first = vec2<f32>(1e9, 1e9);
    var last = vec2<f32>(-1e9, -1e9);
    for (var k = 0u; k < 4u; k++) {
        let c = vec2<f32>(select(low.x, high.x, (k & 1u) == 1u), select(low.y, high.y, k > 1u));
        let v = vec2<f32>(dot(tile_image_back_x(), c), dot(tile_image_back_y(), c));
        first = min(first, floor(v));
        last = max(last, ceil(v));
    }
    var pile = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    for (var j = i32(first.y); j <= i32(last.y); j++) {
        for (var n = i32(first.x); n <= i32(last.x); n++) {
            let at = p - f32(n) * tile_image_step_i() - f32(j) * tile_image_step_j();
            let inside_x = at.x > f32(d.x) - grow && at.x < f32(d.x + i32(d.w)) + grow;
            let inside_y = at.y > f32(d.y) - grow && at.y < f32(d.y + i32(d.h)) + grow;
            if (inside_x && inside_y) {
                let c = cell_at(at);
                pile = c + pile * (1.0 - c.w);
            }
        }
    }
    if (pile.w > 0.0) {
        pile = vec4<f32>(pile.xyz / pile.w, pile.w);
    }
    put_rgb(i, pile.xyz);
    put_alpha(i, pile.w);
}
