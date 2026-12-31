// An EXIF orientation: the source pixel is origin + x·across + y·down
// (`Orientation::affine`, a crop's origin folded in): source 0 where it
// lies, 0 (colour and alpha) elsewhere; an image without alpha keeps none.
fn body(i: u32, x: i32, y: i32) {
    let ch = max(out_desc().ch, 1u);
    let sx = turn_ox() + x * turn_ax() + y * turn_dx();
    let sy = turn_oy() + x * turn_ay() + y * turn_dy();
    for (var c = 0u; c < ch; c++) {
        put(i, c, src_sample(0u, sx, sy, c));
    }
    put_alpha(i, src_alpha(0u, sx, sy));
}
