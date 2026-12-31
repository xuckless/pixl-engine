// What brush strokes paint (`document::paint_content`,
// `pattern_paint_content`, `stroke_pickup_content`, `EraseStrokes`), by the
// strokes' table on source 0. Nothing is painted outside `lo..hi`.
// what 0 the colour; 1 a tile's texels (source 1: a texel's column for each
// of dst's, its row for each, then the tile, four words a texel); 2 the
// backdrop (source 1) erased, under a mask (source 2, when bound); 3, on one
// thread, the colour each segment lays down, from the backdrop (source 1);
// 4 those colours (source 1) laid segment over segment.
fn axis(whole: i32, part: f32, n: i32) -> vec2<f32> {
    let f = part - 0.5;
    let k = whole + i32(floor(f));
    if (k < 0) {
        return vec2<f32>(0.0, 0.0);
    }
    if (k >= n - 1) {
        return vec2<f32>(f32(n - 1), 0.0);
    }
    return vec2<f32>(f32(k), f - floor(f));
}

// `backdrop_at` a segment's start moved by `by`.
fn picked(at: u32, by: vec2<f32>) -> vec3<f32> {
    let u = axis(table(at), src_value(0u, at + 2u) + by.x, table(2u));
    let v = axis(table(at + 1u), src_value(0u, at + 3u) + by.y, table(3u));
    let x0 = i32(u.x);
    let y0 = i32(v.x);
    let x1 = min(x0 + 1, table(2u) - 1);
    let y1 = min(y0 + 1, table(3u) - 1);
    let c00 = src_colour(1u, x0, y0);
    let c01 = src_colour(1u, x0, y1);
    let top = c00 + u.y * (src_colour(1u, x1, y0) - c00);
    let bottom = c01 + u.y * (src_colour(1u, x1, y1) - c01);
    return top + v.y * (bottom - top);
}

fn pickups() {
    let origin = vec2<f32>(0.0, 0.0);
    var stroke = 0xffffffffu;
    var c = paint_colour();
    for (var s = 0u; s < src0[12]; s++) {
        let at = src0[11] + SEGMENT * s;
        if (src0[at + 13u] != stroke) {
            stroke = src0[at + 13u];
            c = paint_colour();
            if (paint_loaded() == 0u) {
                c = picked(at, origin);
            }
        }
        dst[3u * s] = c.x;
        dst[3u * s + 1u] = c.y;
        dst[3u * s + 2u] = c.z;
        let end = picked(at, vec2<f32>(src_value(0u, at + 4u), src_value(0u, at + 5u)));
        c += paint_amount() * (end - c);
    }
}

fn body(i: u32, x: i32, y: i32) {
    if (paint_what() == 3u) {
        pickups();
        return;
    }
    if (paint_what() == 2u) {
        var m = 1.0;
        if (src_desc(2u).bound == 1u) {
            m = src_sample(2u, x, y, 0u);
        }
        put_rgb(i, src_rgb(1u, x, y));
        put_alpha(i, src_alpha(1u, x, y) * (1.0 - coverage(x, y) * paint_amount() * m));
        return;
    }
    if (x < paint_lo_x() || y < paint_lo_y() || x >= paint_hi_x() || y >= paint_hi_y()) {
        put_rgb(i, vec3<f32>(0.0, 0.0, 0.0));
        put_alpha(i, 0.0);
        return;
    }
    switch paint_what() {
        case 0u: {
            put_rgb(i, paint_colour());
            put_alpha(i, coverage(x, y));
        }
        case 1u: {
            let d = out_desc();
            let t = d.w + d.h + 4u * (src1[d.w + i / d.w] + src1[i % d.w]);
            put_rgb(i, vec3<f32>(src_value(1u, t), src_value(1u, t + 1u), src_value(1u, t + 2u)));
            put_alpha(i, coverage(x, y) * src_value(1u, t + 3u));
        }
        default: {
            let c = laid_over(vec4<f32>(0.0, 0.0, 0.0, 0.0), x, y);
            put_rgb(i, c.xyz);
            put_alpha(i, c.w);
        }
    }
}
