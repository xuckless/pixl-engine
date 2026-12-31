// `WarpGrid` (`document::warp_displacement`): the grid's offsets, bilinear
// over the content box `rect` (x0, y0, x1, y1), the point clamped to it;
// the source point is p less the offset.
fn warp_grid_axis(v: f32, lo: f32, hi: f32, n: u32) -> f32 {
    if (hi > lo) {
        return clamp((v - lo) / (hi - lo) * f32(n - 1u), 0.0, f32(n - 1u));
    }
    return 0.0;
}

fn warp_grid_at(x: u32, y: u32) -> vec2<f32> {
    let o = 2u * (y * warp_grid_cols() + x);
    return vec2<f32>(warp_grid_offsets(o), warp_grid_offsets(o + 1u));
}

fn map(x: i32, y: i32, c: u32) -> vec4<f32> {
    let p = vec2<f32>(f32(x) + 0.5, f32(y) + 0.5);
    let cols = warp_grid_cols();
    let rows = warp_grid_rows();
    let fx = warp_grid_axis(p.x, warp_grid_rect(0u), warp_grid_rect(2u), cols);
    let fy = warp_grid_axis(p.y, warp_grid_rect(1u), warp_grid_rect(3u), rows);
    let x0 = u32(floor(fx));
    let y0 = u32(floor(fy));
    let x1 = min(x0 + 1u, cols - 1u);
    let y1 = min(y0 + 1u, rows - 1u);
    let tx = fx - f32(x0);
    let ty = fy - f32(y0);
    let d = (warp_grid_at(x0, y0) * (1.0 - tx) + warp_grid_at(x1, y0) * tx) * (1.0 - ty)
        + (warp_grid_at(x0, y1) * (1.0 - tx) + warp_grid_at(x1, y1) * tx) * ty;
    return vec4<f32>(p - d, 1.0, 1.0);
}

fn post_alpha(x: i32, y: i32, a: f32) -> f32 {
    return a;
}
