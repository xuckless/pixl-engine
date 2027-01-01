// The stamps template: a run of placed pictures laid on the output in one
// dispatch (`tpl_tiles.wgsl`), each as `Place` then `Composite` make it: the
// same taps (`gather.wgsl`) and the same source-over (`over.wgsl`). A record
// is 23 words: H⁻¹ (9), the depth row (3), `clip_on`, the clip (2), the
// opacity, the rectangle it may touch (x0, y0, x1, y1, canvas pixels, half
// open) and the frame `Dissolve` counts in (x, y, width).

const RECORD_WORDS: u32 = 23u;

fn head_at() -> u32 {
    return stamps_words_at();
}

fn stamp_vec3(at: u32) -> vec3<f32> {
    return vec3<f32>(word(at), word(at + 1u), word(at + 2u));
}

// The record at `r` laid on `below` (colour and alpha) at canvas pixel (x, y).
fn lay_record(r: u32, below: vec4<f32>, x: i32, y: i32) -> vec4<f32> {
    if (x < bitcast<i32>(p[r + 16u]) || y < bitcast<i32>(p[r + 17u]) || x >= bitcast<i32>(p[r + 18u]) || y >= bitcast<i32>(p[r + 19u])) {
        return below;
    }
    let placed = PlaneMap(stamp_vec3(r), stamp_vec3(r + 3u), stamp_vec3(r + 6u), stamp_vec3(r + 9u), p[r + 12u], vec2<f32>(word(r + 13u), word(r + 14u)));
    var cs = vec3<f32>(0.0, 0.0, 0.0);
    var s = word(r + 15u) * gather_point(place_at(placed, x, y), 0u, max(out_desc().ch, 1u), &cs);
    if (stamps_mode() == 1u && s > 0.0 && s < 1.0) {
        s = select(0.0, 1.0, dissolved(u32(x - bitcast<i32>(p[r + 20u])), u32(y - bitcast<i32>(p[r + 21u])), p[r + 22u]) < s);
    }
    return source_over(below.xyz, below.w, cs, s, stamps_mode(), stamps_clamp_inputs(), stamps_enter(), stamps_leave());
}
