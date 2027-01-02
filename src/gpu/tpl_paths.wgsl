// The paths template: a run of document paths laid on the output in one
// dispatch (`tpl_tiles.wgsl`), each as its vector node then `Composite` make it:
// the same coverage and paint (`vector_parts.wgsl`, `ramp_parts.wgsl`) and the
// same source-over (`over.wgsl`). Source 0 holds every entry's lists and data
// end to end.
//
// A record is 49 words: the rectangle it may touch (x0, y0, x1, y1, half open,
// inside every clip's picture), the composite's opacity, the frame `Dissolve`
// counts in (x, y, width), the blend (mode, clamp, the moves in and out, 18
// words each), its first entry, and how many of them paint and clip. The
// entries follow the run's tile lists: a record's paints, bottom first, each
// laid Normal on the one before (a group at full opacity), then the paths whose
// coverage multiplies into its mask (clips). An entry is 32 words: a path's
// header (`load_ink`, 26) or a ramp's (`load_ramp`), where its lists and its
// data begin in source 0, and its picture's corner, width and height (pixels).

const RECORD_WORDS: u32 = 49u;
const ENTRY_WORDS: u32 = 32u;
// A header's first word (`load_ink`'s `cover`) where the paint is a ramp.
const RAMP_COVER: u32 = 4u;

var<private> lists_at: u32;
var<private> data_at: u32;

fn head_at() -> u32 {
    return paths_words_at();
}

// Where the entries begin: past the run's records and tile lists.
fn entries_begin() -> u32 {
    let records = p[head_at()];
    let tiles = p[head_at() + 1u];
    let starts = head_at() + 2u + records * RECORD_WORDS + tiles;
    return starts + tiles + 1u + p[starts + tiles];
}

fn list_word(i: u32) -> u32 {
    return src0[lists_at + i];
}

fn shape_data(i: u32) -> f32 {
    return bitcast<f32>(src0[data_at + i]);
}

// The picture drawn on, or the one in source 1 where the run starts from that.
fn start_at(i: u32, x: i32, y: i32) -> vec4<f32> {
    let d = src_desc(1u);
    if (d.w == 0u) {
        return vec4<f32>(get_rgb(i), get_alpha(i));
    }
    if (!inside(d, x, y)) {
        return vec4<f32>(0.0, 0.0, 0.0, 0.0);
    }
    let k = pixel_of(d, x, y);
    let o = k * d.ch;
    var c = vec3<f32>(src_value(1u, o), 0.0, 0.0);
    if (d.ch == 3u) {
        c = vec3<f32>(c.x, src_value(1u, o + 1u), src_value(1u, o + 2u));
    }
    var a = 1.0;
    if (d.alpha == 1u) {
        a = src_value(1u, d.w * d.h * d.ch + k);
    }
    return vec4<f32>(c, a);
}

fn ramp_stop(i: u32) -> f32 {
    return shape_data(i);
}

// A ramp's header: `RAMP_COVER`, whether every stop is opaque, the canvas
// scale, then `ramp_head`'s words.
fn load_ramp(at: u32) {
    ramp_head = RampHead(
        vec3<f32>(word(at + 4u), word(at + 5u), word(at + 6u)),
        vec3<f32>(word(at + 7u), word(at + 8u), word(at + 9u)),
        p[at + 10u],
        p[at + 11u],
        vec2<f32>(word(at + 12u), word(at + 13u)),
        vec2<f32>(word(at + 14u), word(at + 15u)),
        word(at + 16u),
        word(at + 17u),
        word(at + 18u),
        p[at + 19u],
    );
}

// The colour and coverage (a ramp's alpha) of the entry at `at` at canvas
// pixel (x, y): zeros outside its picture and where a path covers nothing, as
// its vector node writes them. A clip asks for no paint.
fn entry_at(at: u32, x: i32, y: i32, paint: bool) -> vec4<f32> {
    let px = x - bitcast<i32>(p[at + 28u]);
    let py = y - bitcast<i32>(p[at + 29u]);
    if (px < 0 || py < 0 || u32(px) >= p[at + 30u] || u32(py) >= p[at + 31u]) {
        return vec4<f32>(0.0, 0.0, 0.0, 0.0);
    }
    data_at = p[at + 27u];
    let centre = vec2<f32>(f32(x), f32(y)) + vec2<f32>(0.5, 0.5);
    if (!FILLS && p[at] == RAMP_COVER) {
        load_ramp(at);
        var c = ramp_at(centre / vec2<f32>(word(at + 2u), word(at + 3u)));
        // An opaque ramp has no alpha plane: its alpha reads as 1 exactly.
        if (p[at + 1u] == 1u) {
            c.a = 1.0;
        }
        return c;
    }
    load_ink(at);
    lists_at = p[at + 26u];
    let q = centre / ink.per_canvas;
    // A gradient over the canvas covers all of its picture.
    if (!FILLS && ink.cover == 0u) {
        return vec4<f32>(paint_at(q), 1.0);
    }
    let cov = path_cover(q);
    if (cov <= 0.0) {
        return vec4<f32>(0.0, 0.0, 0.0, 0.0);
    }
    if (!paint) {
        return vec4<f32>(0.0, 0.0, 0.0, cov);
    }
    return vec4<f32>(paint_at(q), cov);
}

// The record at `r` laid on `below` (colour and alpha) at canvas pixel (x, y).
fn lay_record(r: u32, below: vec4<f32>, x: i32, y: i32) -> vec4<f32> {
    if (x < bitcast<i32>(p[r]) || y < bitcast<i32>(p[r + 1u]) || x >= bitcast<i32>(p[r + 2u]) || y >= bitcast<i32>(p[r + 3u])) {
        return below;
    }
    let first = entries_begin() + p[r + 46u] * ENTRY_WORDS;
    if (FILLS) {
        let c = entry_at(first, x, y, true);
        if (c.w <= 0.0) {
            return below;
        }
        return source_over(below.xyz, below.w, c.xyz, word(r + 4u) * c.w, 0u, 0u, 0u, 0u);
    }
    let paints = p[r + 47u];
    let clips = p[r + 48u];
    // The clips (they follow the paints) before any paint's edge is read:
    // nothing shows where one covers nothing. One call for all of them: the
    // driver compiles a copy of the path's coverage for each.
    var mask = 1.0;
    var top = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    for (var k = 0u; k < clips + paints; k++) {
        let clip = k < clips;
        let n = select(k - clips, paints + k, clip);
        let c = entry_at(first + n * ENTRY_WORDS, x, y, !clip);
        if (clip) {
            mask *= c.w;
            if (mask <= 0.0) {
                return below;
            }
        } else if (n == 0u) {
            top = c;
        } else {
            top = source_over(top.xyz, top.w, c.xyz, c.w, 0u, 0u, 0u, 0u);
        }
    }
    if (top.w <= 0.0) {
        return below;
    }
    let mode = p[r + 8u];
    var s = word(r + 4u) * top.w * mask;
    if (mode == 1u && s > 0.0 && s < 1.0) {
        s = select(0.0, 1.0, dissolved(u32(x - bitcast<i32>(p[r + 5u])), u32(y - bitcast<i32>(p[r + 6u])), p[r + 7u]) < s);
    }
    return source_over(below.xyz, below.w, top.xyz, s, mode, p[r + 9u], r + 10u, r + 28u);
}
