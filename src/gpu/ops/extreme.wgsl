// One step of `mask_raster::grow`'s sliding extreme along an axis: the
// extreme of source 0 at the pixel and `stride` either side, held to the
// line. Windows of half-width R become ones of R + stride (stride <= 2R + 1);
// at a line's end the held tap's window is the clipped one. An erosion's
// last step zeroes the `zero_lo` first and `zero_hi` last samples.
fn body(i: u32, x: i32, y: i32) {
    let d = out_desc();
    let down = extreme_axis() == 1u;
    let n = select(i32(d.w), i32(d.h), down);
    let at = select(x - d.x, y - d.y, down);
    let lo = max(at - extreme_stride(), 0) - at;
    let hi = min(at + extreme_stride(), n - 1) - at;
    let line = select(1, i32(d.w), down);
    let v = vec3<f32>(src_value(0u, i), src_value(0u, u32(i32(i) + lo * line)), src_value(0u, u32(i32(i) + hi * line)));
    if (extreme_shrink() == 0u) {
        put(i, 0u, max(v.x, max(v.y, v.z)));
    } else if (at < extreme_zero_lo() || at >= n - extreme_zero_hi()) {
        put(i, 0u, 0.0);
    } else {
        put(i, 0u, min(v.x, min(v.y, v.z)));
    }
}
