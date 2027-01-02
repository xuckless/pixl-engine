// A part of a picture drawn over it where it lies (`plan::moved`): source 0
// into the output, one thread a pixel of the source, which lies in the output.
// Where the output has an alpha plane and the part none, that is 1.
fn body(i: u32, _x: i32, _y: i32) {
    let d = src_desc(0u);
    let on = out_desc();
    let ch = max(on.ch, 1u);
    let at = pixel_of(on, d.x + i32(i % d.w), d.y + i32(i / d.w));
    for (var c = 0u; c < ch; c++) {
        dst[at * ch + c] = src_value(0u, i * ch + c);
    }
    if (on.alpha == 1u) {
        var a = 1.0;
        if (d.alpha == 1u) {
            a = src_value(0u, d.w * d.h * d.ch + i);
        }
        dst[on.w * on.h * on.ch + at] = a;
    }
}
