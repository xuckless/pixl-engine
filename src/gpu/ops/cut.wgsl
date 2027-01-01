// `ImageValue::cut` / `PlaneValue::cut`, the source read `(dx, dy)` from
// the output pixel (0, 0 for a cut; a crop's origin for Framing without a
// warp): source 0 where it lies, 0 (colour and alpha) elsewhere; an image
// without alpha keeps none.
fn body(i: u32, x: i32, y: i32) {
    // Each descriptor read once: a cut is all memory.
    let d = src_desc(0u);
    let on = out_desc();
    let ch = max(on.ch, 1u);
    let sx = x + cut_dx();
    let sy = y + cut_dy();
    let lies = inside(d, sx, sy);
    let k = pixel_of(d, sx, sy);
    for (var c = 0u; c < ch; c++) {
        var v = 0.0;
        if (lies) {
            v = src_value(0u, k * max(d.ch, 1u) + c);
        }
        dst[i * ch + c] = v;
    }
    if (on.alpha == 1u) {
        var a = f32(lies);
        if (lies && d.alpha == 1u) {
            a = src_value(0u, d.w * d.h * d.ch + k);
        }
        dst[on.w * on.h * on.ch + i] = a;
    }
}
