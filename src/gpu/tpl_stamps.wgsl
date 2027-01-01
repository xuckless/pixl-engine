// The stamps template: a run of placed pictures laid on the output in one
// dispatch, each as `Place` then `Composite` make it: the same taps
// (`gather.wgsl`) and the same source-over (`over.wgsl`), in the run's order,
// the pixel's running colour held in a register in place of the output.
//
// One thread a pixel of each 32 × 32 tile that any record touches, and p[0] is
// their count. The fields' words: the records' count, the tiles' count, the
// records, the tiles (their place in the picture, row by row), where each
// tile's entries start (one more than the tiles), and the entries: records, in
// order. A record is 23 words: H⁻¹ (9), the depth row (3), `clip_on`, the
// clip (2), the opacity, the rectangle it may touch (x0, y0, x1, y1, canvas
// pixels, half open) and the frame `Dissolve` counts in (x, y, width).

const STAMP_WORDS: u32 = 23u;

fn stamp_vec3(at: u32) -> vec3<f32> {
    return vec3<f32>(word(at), word(at + 1u), word(at + 2u));
}

// The record at `r` laid on `below` (colour and alpha) at canvas pixel (x, y).
fn stamp_lay(r: u32, below: vec4<f32>, x: i32, y: i32) -> vec4<f32> {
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

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let t = thread_index(gid, groups);
    if (t >= p[0]) {
        return;
    }
    let d = out_desc();
    let records = p[stamps_words_at()];
    let tiles = p[stamps_words_at() + 1u];
    let records_at = stamps_words_at() + 2u;
    let tiles_at = records_at + records * STAMP_WORDS;
    let starts_at = tiles_at + tiles;
    let entries_at = starts_at + tiles + 1u;
    let k = t / 1024u;
    let tile = p[tiles_at + k];
    let across = (d.w + 31u) / 32u;
    let px = (tile % across) * 32u + t % 32u;
    let py = (tile / across) * 32u + (t / 32u) % 32u;
    if (px >= d.w || py >= d.h) {
        return;
    }
    let i = py * d.w + px;
    let x = d.x + i32(px);
    let y = d.y + i32(py);
    var held = vec4<f32>(get_rgb(i), get_alpha(i));
    for (var e = p[starts_at + k]; e < p[starts_at + k + 1u]; e++) {
        held = stamp_lay(records_at + p[entries_at + e] * STAMP_WORDS, held, x, y);
    }
    put_rgb(i, held.xyz);
    put_alpha(i, held.w);
}
