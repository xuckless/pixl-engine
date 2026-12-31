// `document::Laid::lay`: the segments of the table (source 0) that reach
// (x, y), each in its own colour (three words a segment, source 1), over the
// straight RGBA `under`.
fn laid_over(under: vec4<f32>, x: i32, y: i32) -> vec4<f32> {
    var c = under.xyz;
    var a = under.w;
    let pairs = pairs_at(x, y);
    for (var k = pairs.x; k < pairs.y; k++) {
        let at = src0[k];
        let w = src_value(0u, at + 11u) * segment(at, x, y);
        if (w > 0.0) {
            let s = 3u * ((at - src0[11]) / SEGMENT);
            let over = vec3<f32>(src_value(1u, s), src_value(1u, s + 1u), src_value(1u, s + 2u));
            let sum = w + a * (1.0 - w);
            c = (over * w + c * a * (1.0 - w)) / sum;
            a = sum;
        }
    }
    return vec4<f32>(c, a);
}
