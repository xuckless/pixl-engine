// `detail::blurred` along an axis: every channel of source 0 under the
// Gaussian, mirrored at the picture's edges.

fn body(i: u32, _x: i32, _y: i32) {
    let d = out_desc();
    let down = blur_image_axis() == 1u;
    let x = i32(i % d.w);
    let y = i32(i / d.w);
    let ch = max(d.ch, 1u);
    var sum = vec3<f32>(0.0, 0.0, 0.0);
    for (var j = -blur_image_radius(); j <= blur_image_radius(); j++) {
        let w = exp(-f32(j * j) / blur_image_two_sigma_squared());
        var at = u32(y) * d.w + u32(mirrored(x + j, i32(d.w)));
        if (down) {
            at = u32(mirrored(y + j, i32(d.h))) * d.w + u32(x);
        }
        for (var c = 0u; c < ch; c++) {
            sum[c] += w * src_value(0u, at * ch + c);
        }
    }
    for (var c = 0u; c < ch; c++) {
        put(i, c, sum[c] / blur_image_total());
    }
}
