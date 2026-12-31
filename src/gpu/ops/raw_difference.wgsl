
// `ahd::median_refine`'s planes: channel `channel` less green, of the
// picture on src0 (a rectangle of the area), into dst (the area's plane).
fn kernel(i: u32) {
    let d = src_desc(0u);
    let col = d.x + i32(i % d.w);
    let row = d.y + i32(i / d.w);
    dst[u32(row) * mosaic_w() + u32(col)] = src_value(0u, 3u * i + raw_difference_channel()) - src_value(0u, 3u * i + 1u);
}
