// Which blocks of a picture's texels are clear (`raster::CLEAR_BLOCK` a side),
// one thread a block of source 0: a word each from `at` of the output, 1 where
// any of its texels has an alpha but 0.
fn body(i: u32, _x: i32, _y: i32) {
    let s = src_desc(0u);
    let across = (s.w + 7u) / 8u;
    let from_x = (i % across) * 8u;
    let from_y = (i / across) * 8u;
    var held = false;
    for (var y = from_y; y < min(from_y + 8u, s.h) && !held; y++) {
        for (var x = from_x; x < min(from_x + 8u, s.w); x++) {
            held = held || src_value(0u, s.w * s.h * s.ch + y * s.w + x) != 0.0;
        }
    }
    dst[scene_clear_at() + i] = select(0.0, 1.0, held);
}
