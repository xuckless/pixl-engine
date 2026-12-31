// `ImageValue::cut` / `PlaneValue::cut`, the source read `(dx, dy)` from
// the output pixel (0, 0 for a cut; a crop's origin for Framing without a
// warp): source 0 where it lies, 0 (colour and alpha) elsewhere; an image
// without alpha keeps none.
fn body(i: u32, x: i32, y: i32) {
    let ch = max(out_desc().ch, 1u);
    let sx = x + cut_dx();
    let sy = y + cut_dy();
    for (var c = 0u; c < ch; c++) {
        put(i, c, src_sample(0u, sx, sy, c));
    }
    put_alpha(i, src_alpha(0u, sx, sy));
}
