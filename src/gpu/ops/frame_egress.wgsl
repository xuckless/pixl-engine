// An image into a caller's texture's layout: interleaved RGBA, f16 pairs or
// f32 words, `row` pixels from one line to the next. Written through the
// atomic words so that a pair of halves is never handled as an f32.
fn put_word(i: u32, v: u32) {
    atomicStore(&flags[i], v);
}

fn body(i: u32, x: i32, y: i32) {
    let d = out_desc();
    let c = vec4<f32>(src_colour(0u, x, y), src_alpha(0u, x, y));
    let at = u32(y - d.y) * frame_egress_row() + u32(x - d.x);
    if (frame_egress_f16() == 1u) {
        put_word(at * 2u, pack2x16float(c.xy));
        put_word(at * 2u + 1u, pack2x16float(c.zw));
        return;
    }
    for (var k = 0u; k < 4u; k = k + 1u) {
        put_word(at * 4u + k, bitcast<u32>(c[k]));
    }
}
