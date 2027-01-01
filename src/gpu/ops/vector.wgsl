// The document's vector rasteriser in f32 (`document.rs`, f64 there): a
// paint (`ResolvedPaint::at`: 0 solid, 1 linear, 2 radial; 3 the tile on
// source 1, `paint::tile_table`) times a coverage (`ink.cover`: 0 none, the
// image opaque; 1 the plane on source 0; 2 a path's fill; 3 a stroke's). The
// header is the field `shape`, the lists are on source 2 (`vector_parts.wgsl`).
fn list_word(i: u32) -> u32 {
    return src_word(2u, i);
}

fn shape_data(i: u32) -> f32 {
    return vector_data(i);
}

fn body(i: u32, x: i32, y: i32) {
    load_ink(vector_shape_at());
    let p = (vec2<f32>(f32(x), f32(y)) + vec2<f32>(0.5, 0.5)) / ink.per_canvas;
    var cov = 1.0;
    switch ink.cover {
        case 1u: {
            cov = src_sample(0u, x, y, 0u);
        }
        case 2u, 3u: {
            let w = out_desc().w;
            cov = path_cover(p, i % w, i / w, w);
        }
        default: {}
    }
    if (cov <= 0.0) {
        put_rgb(i, vec3<f32>(0.0, 0.0, 0.0));
        put_alpha(i, 0.0);
        return;
    }
    if (ink.kind == 3u) {
        let d = out_desc();
        let texel = d.w + d.h + 4u * (src1[i % d.w] + src1[d.w + i / d.w]);
        put_rgb(i, vec3<f32>(src_value(1u, texel), src_value(1u, texel + 1u), src_value(1u, texel + 2u)));
        put_alpha(i, cov * src_value(1u, texel + 3u));
        return;
    }
    put_rgb(i, paint_at(p));
    put_alpha(i, cov);
}
