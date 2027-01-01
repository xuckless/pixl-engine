// The paths template: a run of document paths laid on the output in one
// dispatch (`tpl_tiles.wgsl`), each as its vector node then `Composite` make it:
// the same coverage and paint (`vector_parts.wgsl`) and the same source-over
// (`over.wgsl`). Source 0 holds every record's lists and data end to end.
//
// A record is 73 words: the header (`load_ink`, 22), where its lists and its
// data begin in source 0, its picture's corner and width (canvas pixels, what
// its tiles count in), the rectangle it may touch (x0, y0, x1, y1, half open),
// the composite's opacity, the frame `Dissolve` counts in (x, y, width), and
// the blend (mode, clamp, the moves in and out, 18 words each).

const RECORD_WORDS: u32 = 73u;

var<private> lists_at: u32;
var<private> data_at: u32;

fn head_at() -> u32 {
    return paths_words_at();
}

fn list_word(i: u32) -> u32 {
    return src0[lists_at + i];
}

fn shape_data(i: u32) -> f32 {
    return bitcast<f32>(src0[data_at + i]);
}

fn start_at(i: u32, x: i32, y: i32) -> vec4<f32> {
    return vec4<f32>(get_rgb(i), get_alpha(i));
}

// The record at `r` laid on `below` (colour and alpha) at canvas pixel (x, y).
fn lay_record(r: u32, below: vec4<f32>, x: i32, y: i32) -> vec4<f32> {
    if (x < bitcast<i32>(p[r + 27u]) || y < bitcast<i32>(p[r + 28u]) || x >= bitcast<i32>(p[r + 29u]) || y >= bitcast<i32>(p[r + 30u])) {
        return below;
    }
    load_ink(r);
    lists_at = p[r + 22u];
    data_at = p[r + 23u];
    let q = (vec2<f32>(f32(x), f32(y)) + vec2<f32>(0.5, 0.5)) / ink.per_canvas;
    let cov = path_cover(q, u32(x - bitcast<i32>(p[r + 24u])), u32(y - bitcast<i32>(p[r + 25u])), p[r + 26u]);
    if (cov <= 0.0) {
        return below;
    }
    let mode = p[r + 35u];
    var s = word(r + 31u) * cov;
    if (mode == 1u && s > 0.0 && s < 1.0) {
        s = select(0.0, 1.0, dissolved(u32(x - bitcast<i32>(p[r + 32u])), u32(y - bitcast<i32>(p[r + 33u])), p[r + 34u]) < s);
    }
    return source_over(below.xyz, below.w, paint_at(q), s, mode, p[r + 36u], r + 37u, r + 55u);
}
