// A live stroke's dabs laid onto the page of the canvas held in `tmp`
// (`gpu::live`). A thread is a pixel of the part of the canvas from `part_x`,
// `part_y`, `part_w` across, which lies on the page and, but for a page's
// first fill, on the output.
//
// A page of coverage holds two words a pixel: what the finished strokes cover,
// and the most any segment of this stroke covers. A page of dragged paint
// holds straight RGBA. The table on source 0 holds the finished strokes for a
// fill and the new segments otherwise; `keep` 0 shows them and leaves the
// page as it was (a stroke's one dab, which the second replaces).
//
// what 0 fills a page of coverage; 1 a page of dragged paint (colours on
// source 1); 2 paints; 3 erases the backdrop (source 1) under a mask (source
// 2, when bound); 4 drags (colours on source 1).
fn body(i: u32, _x: i32, _y: i32) {
    let x = live_part_x() + i32(i % live_part_w());
    let y = live_part_y() + i32(i / live_part_w());
    let at = u32(y - live_page_y()) * live_page_w() + u32(x - live_page_x());
    switch live_what() {
        case 0u: {
            tmp[2u * at] = coverage(x, y);
            tmp[2u * at + 1u] = 0.0;
            return;
        }
        case 1u: {
            keep_rgba(at, laid_over(vec4<f32>(0.0, 0.0, 0.0, 0.0), x, y));
            return;
        }
        default: {}
    }
    let k = pixel_of(out_desc(), x, y);
    if (live_what() == 4u) {
        let under = vec4<f32>(tmp[4u * at], tmp[4u * at + 1u], tmp[4u * at + 2u], tmp[4u * at + 3u]);
        let c = laid_over(under, x, y);
        if (live_keep() == 1u) {
            keep_rgba(at, c);
        }
        put_rgb(k, c.xyz);
        put_alpha(k, c.w);
        return;
    }
    var best = tmp[2u * at + 1u];
    let pairs = pairs_at(x, y);
    for (var s = pairs.x; s < pairs.y; s++) {
        best = max(best, segment(src0[s], x, y));
    }
    if (live_keep() == 1u) {
        tmp[2u * at + 1u] = best;
    }
    var m = tmp[2u * at];
    m += live_flow() * best * (1.0 - m);
    m = clamp(m, 0.0, 1.0);
    if (live_what() == 2u) {
        put_rgb(k, live_colour());
        put_alpha(k, m);
        return;
    }
    var held = 1.0;
    if (src_desc(2u).bound == 1u) {
        held = src_sample(2u, x, y, 0u);
    }
    put_rgb(k, src_rgb(1u, x, y));
    put_alpha(k, src_alpha(1u, x, y) * (1.0 - m * live_opacity() * held));
}

fn keep_rgba(at: u32, c: vec4<f32>) {
    tmp[4u * at] = c.x;
    tmp[4u * at + 1u] = c.y;
    tmp[4u * at + 2u] = c.z;
    tmp[4u * at + 3u] = c.w;
}
