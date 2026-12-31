
// The master's guard (Pass 116d): `pixlrgb::Guard` transcribed. Before the
// first stage that runs, `guard_mark` records which pixels are colours;
// after each stage, `guard_step` pulls a pixel that was a colour and is not
// one now back onto the visible range's edge (its luminance and its line
// from white kept, `Y ≤ 0` to black), counts it, and keeps the record as
// `colour || was`.
//
// The decision (colour or not) runs in double-single when p[1] is 1: each
// value an f32 pair `hi + lo`, about 48 bits, so it is the CPU's f64
// decision except within about 1e-14 of the tolerance line (Metal has no
// f64). p[1] = 0 decides in plain f32, for counting what f32 alone would
// flip. The pull is f32 either way. The edges are lines `(e_x, e_y, c)`:
// a point is on the inner side when `e_x·Y − e_y·X − c·S ≥ 0`, the CPU's
// `cross / len ≥ −tolerance` multiplied out, so nothing divides.
//
// Words (`gpu::guard_words`): p[0] pixels, p[1] double-single, p[2] edges,
// p[3] inner edges, p[4] 0; then the tables at the offsets below.

const G_XYZ: u32 = 5u;
const G_REC: u32 = 23u;
const G_FROM: u32 = 41u;
const G_WHITE: u32 = 50u;
const G_INNER: u32 = 52u;

// `x` unchanged, through p[4] (0) where the compiler can't see it. Metal
// compiles with fast math (wgpu leaves MTLCompileOptions at Apple's default),
// which may reassociate `(a − (s − bb)) + (b − bb)` into `a + b − s`, exactly
// 0. So every intermediate of an error-free sum passes through here, and no
// two of them can cancel algebraically (Pass 116d: the Mac's first guard run
// decided 116 hard cases apart; the same code in IEEE f32 decides none).
fn opaque(x: f32) -> f32 {
    return bitcast<f32>(bitcast<u32>(x) ^ p[op_at + 4u]);
}

// `a + b` as hi and its rounding error (Knuth).
fn two_sum(a: f32, b: f32) -> vec2<f32> {
    let s = opaque(a + b);
    let bb = opaque(s - a);
    let av = opaque(s - bb);
    let ea = opaque(a - av);
    let eb = opaque(b - bb);
    return vec2<f32>(s, ea + eb);
}

// `a + b` when |a| ≥ |b|.
fn quick_two_sum(a: f32, b: f32) -> vec2<f32> {
    let s = opaque(a + b);
    let t = opaque(s - a);
    return vec2<f32>(s, b - t);
}

fn ds_add(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    let s = two_sum(a.x, b.x);
    let t = two_sum(a.y, b.y);
    let u = quick_two_sum(s.x, s.y + t.x);
    return quick_two_sum(u.x, u.y + t.y);
}

fn ds_mul(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    let hi = opaque(a.x * b.x);
    let err = fma(a.x, b.x, -hi);
    return quick_two_sum(hi, err + (a.x * b.y + a.y * b.x));
}

fn ds_word(i: u32) -> vec2<f32> {
    return vec2<f32>(word(i), word(i + 1u));
}

// `≥ 0` and `≤ 0` of a pair (both false for NaN, as f64's are).
fn ds_ge0(a: vec2<f32>) -> bool {
    return a.x > 0.0 || (a.x == 0.0 && a.y >= 0.0);
}

fn ds_le0(a: vec2<f32>) -> bool {
    return a.x < 0.0 || (a.x == 0.0 && a.y <= 0.0);
}

// Row `r` of the double-single matrix at `at` times `c` (exact f32s).
fn ds_row(at: u32, r: u32, c: vec3<f32>) -> vec2<f32> {
    let o = at + 6u * r;
    var s = ds_mul(ds_word(o), vec2<f32>(c.x, 0.0));
    s = ds_add(s, ds_mul(ds_word(o + 2u), vec2<f32>(c.y, 0.0)));
    return ds_add(s, ds_mul(ds_word(o + 4u), vec2<f32>(c.z, 0.0)));
}

// The same in f32 (the pairs' high words).
fn f_row(at: u32, r: u32, c: vec3<f32>) -> f32 {
    let o = at + 6u * r;
    return word(o) * c.x + word(o + 2u) * c.y + word(o + 4u) * c.z;
}

// The line at `at` against (X, Y, S): on its inner side.
fn ds_inside(at: u32, x: vec2<f32>, y: vec2<f32>, s: vec2<f32>) -> bool {
    let t = ds_add(
        ds_add(ds_mul(ds_word(at), y), -ds_mul(ds_word(at + 2u), x)),
        -ds_mul(ds_word(at + 4u), s),
    );
    return ds_ge0(t);
}

fn f_inside(at: u32, x: f32, y: f32, s: f32) -> bool {
    return word(at) * y - word(at + 2u) * x - word(at + 4u) * s >= 0.0;
}

// `Guard::colour`, in double-single.
fn ds_colour(c: vec3<f32>) -> bool {
    if (all(c == vec3<f32>(0.0, 0.0, 0.0))) {
        return true;
    }
    if (ds_ge0(ds_row(op_at + G_REC, 0u, c)) && ds_ge0(ds_row(op_at + G_REC, 1u, c)) && ds_ge0(ds_row(op_at + G_REC, 2u, c))) {
        return true;
    }
    let x = ds_row(op_at + G_XYZ, 0u, c);
    let y = ds_row(op_at + G_XYZ, 1u, c);
    let s = ds_add(ds_add(x, y), ds_row(op_at + G_XYZ, 2u, c));
    if (ds_le0(y) || ds_le0(s)) {
        return false;
    }
    var inner = true;
    for (var e = 0u; e < p[op_at + 3u]; e++) {
        if (!ds_inside(op_at + G_INNER + 6u * e, x, y, s)) {
            inner = false;
            break;
        }
    }
    if (inner) {
        return true;
    }
    let edges = op_at + G_INNER + 6u * p[op_at + 3u];
    for (var e = 0u; e < p[op_at + 2u]; e++) {
        if (!ds_inside(edges + 6u * e, x, y, s)) {
            return false;
        }
    }
    return true;
}

// `Guard::colour`, in f32.
fn f_colour(c: vec3<f32>) -> bool {
    if (all(c == vec3<f32>(0.0, 0.0, 0.0))) {
        return true;
    }
    if (f_row(op_at + G_REC, 0u, c) >= 0.0 && f_row(op_at + G_REC, 1u, c) >= 0.0 && f_row(op_at + G_REC, 2u, c) >= 0.0) {
        return true;
    }
    let x = f_row(op_at + G_XYZ, 0u, c);
    let y = f_row(op_at + G_XYZ, 1u, c);
    let s = x + y + f_row(op_at + G_XYZ, 2u, c);
    if (y <= 0.0 || s <= 0.0) {
        return false;
    }
    var inner = true;
    for (var e = 0u; e < p[op_at + 3u]; e++) {
        if (!f_inside(op_at + G_INNER + 6u * e, x, y, s)) {
            inner = false;
            break;
        }
    }
    if (inner) {
        return true;
    }
    let edges = op_at + G_INNER + 6u * p[op_at + 3u];
    for (var e = 0u; e < p[op_at + 2u]; e++) {
        if (!f_inside(edges + 6u * e, x, y, s)) {
            return false;
        }
    }
    return true;
}

fn is_colour(c: vec3<f32>) -> bool {
    if (p[op_at + 1u] == 1u) {
        return ds_colour(c);
    }
    return f_colour(c);
}

// `Guard::pull`: onto the range's edge along the line from white in
// (X/Y, Z/Y), Y kept; Y ≤ 0, or a pull f32 cannot hold, to black. The range is convex there too (a
// projective image of a convex polygon, y > 0 throughout), so the exit is
// the nearest edge line ahead: the smallest positive `along`, with no test
// of where on its segment it lands. In exact arithmetic that is the CPU's
// answer; the CPU's segment test only adds a rounding edge at a vertex,
// where fast math put a ray through a corner outside both segments and the
// pixel stayed out (Pass 116d, the second Mac run).
fn pull(c: vec3<f32>) -> vec3<f32> {
    let yy = ds_row(op_at + G_XYZ, 1u, c);
    if (ds_le0(yy)) {
        return vec3<f32>(0.0, 0.0, 0.0);
    }
    let x = ds_row(op_at + G_XYZ, 0u, c).x;
    let y = yy.x;
    let z = ds_row(op_at + G_XYZ, 2u, c).x;
    let w = vec2<f32>(word(op_at + G_WHITE), word(op_at + G_WHITE + 1u));
    let d = vec2<f32>(x / y, z / y) - w;
    let n = p[op_at + 2u];
    let ac = op_at + G_INNER + 6u * p[op_at + 3u] + 6u * n;
    var k = 1.0;
    for (var i = 0u; i < n; i++) {
        // Each edge as its start less white and its direction, made in f64.
        let o = ac + 4u * i;
        let aw = vec2<f32>(word(o), word(o + 1u));
        let e = vec2<f32>(word(o + 2u), word(o + 3u));
        let denom = d.x * e.y - d.y * e.x;
        if (denom == 0.0) {
            continue;
        }
        let along = (aw.x * e.y - aw.y * e.x) / denom;
        if (along > 0.0) {
            k = min(k, along);
        }
    }
    let xyz = vec3<f32>(y * (w.x + k * d.x), y, y * (w.y + k * d.y));
    var out = vec3<f32>(0.0, 0.0, 0.0);
    for (var r = 0u; r < 3u; r++) {
        let o = op_at + G_FROM + 3u * r;
        out[r] = word(o) * xyz.x + word(o + 1u) * xyz.y + word(o + 2u) * xyz.z;
    }
    // `Guard::pull`: a value f32 cannot hold (the subnormal band) is black.
    if (!is_colour(out)) {
        return vec3<f32>(0.0, 0.0, 0.0);
    }
    return out;
}

fn finite(c: vec3<f32>) -> bool {
    let e = vec3<u32>(0x7f800000u, 0x7f800000u, 0x7f800000u);
    return all((bitcast<vec3<u32>>(c) & e) != e);
}

fn guard_mark(i: u32) {
    // The frame was checked on its upload: every sample here is a number.
    colours[i] = u32(is_colour(pixel));
}

fn guard_step(i: u32) {
    let c = pixel;
    // A sample that is not a number is left for the final check to refuse:
    // on the CPU the op's own check refuses it before the guard sees it.
    if (!finite(c)) {
        return;
    }
    let was = colours[i] == 1u;
    let colour = is_colour(c);
    if (was && !colour) {
        pixel = pull(c);
        let before = atomicAdd(&bad[tally + 1u], 1u);
        if (before == 0xffffffffu) {
            atomicAdd(&bad[tally + 2u], 1u);
        }
    }
    colours[i] = u32(colour || was);
}

// The marks over the working buffer as samples, for the tests alone.
fn guard_bits(i: u32) {
    pixel = vec3<f32>(f32(colours[i]), 0.0, 0.0);
}
