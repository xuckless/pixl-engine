// A picture moved (`plan::moved`): source 1's or 2's pixel where one of those
// strips lies, else source 0's, the picture held from the last view. Every
// output pixel lies in one of the three. A source with no alpha plane is 1.
fn body(i: u32, x: i32, y: i32) {
    var k = 0u;
    if (inside(src_desc(1u), x, y)) {
        k = 1u;
    } else if (inside(src_desc(2u), x, y)) {
        k = 2u;
    }
    let d = src_desc(k);
    let on = out_desc();
    let ch = max(on.ch, 1u);
    let at = pixel_of(d, x, y);
    for (var c = 0u; c < ch; c++) {
        dst[i * ch + c] = src_value(k, at * ch + c);
    }
    if (on.alpha == 1u) {
        var a = 1.0;
        if (d.alpha == 1u) {
            a = src_value(k, d.w * d.h * d.ch + at);
        }
        dst[on.w * on.h * on.ch + i] = a;
    }
}
