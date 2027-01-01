// A picture's texels into a scene's materials (`raster::device_materials`),
// one thread a pixel of source 0, from word `at` of the output: its colour,
// premultiplied by its alpha, then the alpha, when it has one; read as
// numbers (`data`), the colour as it is and no alpha.
fn body(i: u32, x: i32, y: i32) {
    let s = src_desc(0u);
    let keeps = s.alpha == 1u && scene_texels_data() == 0u;
    let o = scene_texels_at() + i * (s.ch + select(0u, 1u, keeps));
    var a = 1.0;
    if (keeps) {
        a = src_value(0u, s.w * s.h * s.ch + i);
        dst[o + s.ch] = a;
    }
    for (var c = 0u; c < s.ch; c++) {
        dst[o + c] = src_value(0u, i * s.ch + c) * a;
    }
}
