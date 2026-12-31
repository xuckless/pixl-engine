// `FractalNoise`. The cells and fades are the packer's, made in f64: source
// 1 holds each octave's amplitude, then for each octave five words a column
// (the hash so far at the cell and at the next, the fade) and five a row.
fn corner(column: u32, row: u32) -> f32 {
    let h = vec2<u32>(src1[column], src1[column + 1u]) ^ vec2<u32>(src1[row], src1[row + 1u]);
    let golden = vec2<u32>(0x7f4a7c15u, 0x9e3779b9u);
    let z = mix64(add64(mix64(add64(h, golden)), golden));
    // The top 53 bits as a fraction.
    return f32(z.y) / 4294967296.0 + f32(z.x >> 11u) / 9007199254740992.0;
}

fn body(i: u32, x: i32, y: i32) {
    let d = out_desc();
    let n = fractal_noise_octaves();
    var sum = 0.0;
    for (var k = 0u; k < n; k++) {
        let at = n + k * 5u * (d.w + d.h);
        let column = at + 5u * (i % d.w);
        let row = at + 5u * (d.w + i / d.w);
        let u = src_value(1u, column + 4u);
        let v = src_value(1u, row + 4u);
        let a = corner(column, row);
        let b = corner(column, row + 2u);
        let top = a + (corner(column + 2u, row) - a) * u;
        let bottom = b + (corner(column + 2u, row + 2u) - b) * u;
        sum += src_value(1u, k) * (top + (bottom - top) * v);
    }
    put_rgb(i, src_colour(0u, x, y) * sum);
    put_alpha(i, src_alpha(0u, x, y));
}
