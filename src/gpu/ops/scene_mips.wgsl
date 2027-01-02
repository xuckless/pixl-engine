// One level of a texture in a scene's materials halved into the next
// (`FastPath::MipTextures`), a thread a texel of the smaller one: the mean of
// the four it covers, as they are held (linear, premultiplied). Both lie in the
// output, apart.
fn body(i: u32, _x: i32, _y: i32) {
    let w = scene_mips_width();
    let h = scene_mips_height();
    let stride = scene_mips_stride();
    let across = max(w / 2u, 1u);
    let x = i % across;
    let y = i / across;
    let x0 = min(2u * x, w - 1u);
    let x1 = min(2u * x + 1u, w - 1u);
    let y0 = min(2u * y, h - 1u);
    let y1 = min(2u * y + 1u, h - 1u);
    let larger = scene_mips_from();
    let smaller = scene_mips_to() + i * stride;
    for (var c = 0u; c < stride; c++) {
        let top = dst[larger + (y0 * w + x0) * stride + c] + dst[larger + (y0 * w + x1) * stride + c];
        let low = dst[larger + (y1 * w + x0) * stride + c] + dst[larger + (y1 * w + x1) * stride + c];
        dst[smaller + c] = (top + low) * 0.25;
    }
}
