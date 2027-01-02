// The stamps template: a run of layers laid on the output in one dispatch
// (`tpl_tiles.wgsl`), each as `Composite` makes it, over a picture read at the
// pixel or placed as `Place` places it: the same taps (`gather.wgsl`) and the
// same source-over (`over.wgsl`). A record is 70 words: H⁻¹ (9), the depth row
// (3), `clip_on`, the clip (2), the opacity, the rectangle it may touch (x0,
// y0, x1, y1, canvas pixels, half open), the frame `Dissolve` counts in (x, y,
// width), whether the picture is read at the pixel (the placement and the taps
// are then 0), its source slot, whether masked, the mask's slot, the taps'
// kernel and box (x0, y0, x1, y1), and the blend (mode, clamp, the moves in and
// out, 18 words each).
//
// The run's words before its records: whether it starts from the picture in
// slot 0 in place of the output, then the six slots' descriptors.

const RECORD_WORDS: u32 = 70u;

// Slots 3 to 5 stand where the graph family binds its scratch and counters,
// which this kernel does not use (`device::Family::Tiles`).
@group(0) @binding(5) var<storage, read> src3: array<u32>;
@group(0) @binding(6) var<storage, read> src4: array<u32>;
@group(0) @binding(7) var<storage, read> src5: array<u32>;

// The record being laid, which the gather's accessors read.
var<private> rec: u32;

fn head_at() -> u32 {
    return stamps_words_at() + 43u;
}

fn slot_desc(k: u32) -> Desc {
    return desc(stamps_words_at() + 1u + 7u * k);
}

fn slot_value(k: u32, i: u32) -> f32 {
    switch k {
        case 0u: {
            return bitcast<f32>(src0[i]);
        }
        case 1u: {
            return bitcast<f32>(src1[i]);
        }
        case 2u: {
            return bitcast<f32>(src2[i]);
        }
        case 3u: {
            return bitcast<f32>(src3[i]);
        }
        case 4u: {
            return bitcast<f32>(src4[i]);
        }
        default: {
            return bitcast<f32>(src5[i]);
        }
    }
}

fn gather_desc() -> Desc {
    return slot_desc(p[rec + 24u]);
}

fn gather_value(i: u32) -> f32 {
    return slot_value(p[rec + 24u], i);
}

fn gather_kernel() -> u32 {
    return p[rec + 27u];
}

fn gather_lo_x() -> i32 {
    return bitcast<i32>(p[rec + 28u]);
}

fn gather_lo_y() -> i32 {
    return bitcast<i32>(p[rec + 29u]);
}

fn gather_hi_x() -> i32 {
    return bitcast<i32>(p[rec + 30u]);
}

fn gather_hi_y() -> i32 {
    return bitcast<i32>(p[rec + 31u]);
}

// Inside the picture and inside the part of it the record draws: the taps'
// box is that part and a pixel round it. A placed picture's part is all of it;
// a sprite's may be a cell of an atlas, whose neighbours read clear.
fn gather_inside(d: Desc, x: i32, y: i32) -> bool {
    return inside(d, x, y) && x > gather_lo_x() && x < gather_hi_x() && y > gather_lo_y() && y < gather_hi_y();
}

fn gather_alpha_in() -> u32 {
    return 1u;
}

// The picture in the current record's slot at canvas pixel (x, y) as a cut
// reads it: its colour into `out` (a grey value in .x), its alpha returned; 0
// outside it, alpha 1 inside one with no alpha plane.
fn read_at(x: i32, y: i32, out: ptr<function, vec3<f32>>) -> f32 {
    let d = gather_desc();
    if (!inside(d, x, y)) {
        return 0.0;
    }
    let i = pixel_of(d, x, y);
    let o = i * d.ch;
    (*out).x = gather_value(o);
    if (d.ch == 3u) {
        (*out).y = gather_value(o + 1u);
        (*out).z = gather_value(o + 2u);
    }
    if (d.alpha == 0u) {
        return 1.0;
    }
    return gather_value(d.w * d.h * d.ch + i);
}

fn start_at(i: u32, x: i32, y: i32) -> vec4<f32> {
    if (p[stamps_words_at()] == 0u) {
        return vec4<f32>(get_rgb(i), get_alpha(i));
    }
    let d = slot_desc(0u);
    if (!inside(d, x, y)) {
        return vec4<f32>(0.0, 0.0, 0.0, 0.0);
    }
    let k = pixel_of(d, x, y);
    let o = k * d.ch;
    var c = vec3<f32>(slot_value(0u, o), 0.0, 0.0);
    if (d.ch == 3u) {
        c = vec3<f32>(c.x, slot_value(0u, o + 1u), slot_value(0u, o + 2u));
    }
    var a = 1.0;
    if (d.alpha == 1u) {
        a = slot_value(0u, d.w * d.h * d.ch + k);
    }
    return vec4<f32>(c, a);
}

fn record_vec3(at: u32) -> vec3<f32> {
    return vec3<f32>(word(at), word(at + 1u), word(at + 2u));
}

// The record at `r` laid on `below` (colour and alpha) at canvas pixel (x, y).
// Its box, then its mask, are tested before its picture is read.
fn lay_record(r: u32, below: vec4<f32>, x: i32, y: i32) -> vec4<f32> {
    if (x < bitcast<i32>(p[r + 16u]) || y < bitcast<i32>(p[r + 17u]) || x >= bitcast<i32>(p[r + 18u]) || y >= bitcast<i32>(p[r + 19u])) {
        return below;
    }
    var covered = 1.0;
    if (p[r + 25u] == 1u) {
        let m = slot_desc(p[r + 26u]);
        covered = 0.0;
        if (inside(m, x, y)) {
            covered = slot_value(p[r + 26u], pixel_of(m, x, y) * max(m.ch, 1u));
        }
        if (covered == 0.0) {
            return below;
        }
    }
    rec = r;
    var cs = vec3<f32>(0.0, 0.0, 0.0);
    var s = word(r + 15u);
    if (p[r + 23u] == 1u) {
        s = s * read_at(x, y, &cs);
    } else {
        let placed = PlaneMap(record_vec3(r), record_vec3(r + 3u), record_vec3(r + 6u), record_vec3(r + 9u), p[r + 12u], vec2<f32>(word(r + 13u), word(r + 14u)));
        s = s * gather_point(place_at(placed, x, y), 0u, max(out_desc().ch, 1u), &cs);
    }
    s = s * covered;
    let mode = p[r + 32u];
    if (mode == 1u && s > 0.0 && s < 1.0) {
        s = select(0.0, 1.0, dissolved(u32(x - bitcast<i32>(p[r + 20u])), u32(y - bitcast<i32>(p[r + 21u])), p[r + 22u]) < s);
    }
    return source_over(below.xyz, below.w, cs, s, mode, p[r + 33u], r + 34u, r + 52u);
}
