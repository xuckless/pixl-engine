// Brush strokes as a table (`mask_stroke::StrokePlan::words`), source 0 of the
// kernels that paint. Its head: the frame's origin and size, a tile's side,
// the first tile and the tiles across, the tip (0 round, 1 square, 2 flat, 3 a
// bitmap), where the bitmap begins and its width, where the segments begin and
// how many they are, the bitmap's height, and the grain: where it begins, its
// size (0 for none), the frame pixels a texel and its depth. Then for each tile where its pairs begin (and, one past the last,
// where they end); the pairs, a segment each, strokes in order; and the
// segments, eighteen words each: the start's whole pixel (i32) and its
// fraction, so a small brush far from the origin loses nothing in f32, the
// direction, its length squared, the radius and pressure with their changes,
// the stroke's flow, softness and number, the way the tip faces and its change;
// then the pictures.
const TABLE_HEAD: u32 = 19u;
const SEGMENT: u32 = 18u;

fn table(k: u32) -> i32 {
    return bitcast<i32>(src0[k]);
}

// One texel of a picture held in the table.
fn texel(first: u32, side: vec2<i32>, x: i32, y: i32) -> f32 {
    return src_value(0u, first + u32(y * side.x + x));
}

// `mask_stroke::Texture::at` at texel point `p`, its neighbours clamped to
// the picture.
fn tip_ink(p: vec2<f32>) -> f32 {
    let side = vec2<i32>(table(10u), table(13u));
    let f = p - 0.5;
    let k = vec2<i32>(floor(f));
    let t = f - floor(f);
    let a = clamp(k, vec2<i32>(0, 0), side - 1);
    let b = clamp(k + 1, vec2<i32>(0, 0), side - 1);
    let top = mix(texel(src0[9], side, a.x, a.y), texel(src0[9], side, b.x, a.y), t.x);
    let bottom = mix(texel(src0[9], side, a.x, b.y), texel(src0[9], side, b.x, b.y), t.x);
    return mix(top, bottom, t.y);
}

// What the grain leaves at frame point `p`: the same, the picture repeated.
fn grain_kept(p: vec2<f32>) -> f32 {
    let side = vec2<i32>(table(15u), table(16u));
    if (side.x == 0) {
        return 1.0;
    }
    let f = p / src_value(0u, 17u) - 0.5;
    let k = vec2<i32>(floor(f));
    let t = f - floor(f);
    // Frame points are never below 0, so k is never below -1.
    let a = (k + side) % side;
    let b = (k + 1) % side;
    let top = mix(texel(src0[14], side, a.x, a.y), texel(src0[14], side, b.x, a.y), t.x);
    let bottom = mix(texel(src0[14], side, a.x, b.y), texel(src0[14], side, b.x, b.y), t.x);
    return 1.0 - src_value(0u, 18u) * (1.0 - mix(top, bottom, t.y));
}

// The pairs that can reach canvas pixel (x, y): from .x to .y.
fn pairs_at(cx: i32, cy: i32) -> vec2<u32> {
    let x = cx - table(0u);
    let y = cy - table(1u);
    if (x < 0 || y < 0 || x >= table(2u) || y >= table(3u)) {
        return vec2<u32>(0u, 0u);
    }
    let tile = TABLE_HEAD + u32((y / table(4u) - table(6u)) * table(7u) + x / table(4u) - table(5u));
    return vec2<u32>(src0[tile], src0[tile + 1u]);
}

// `mask_stroke::Segment::at` and `document::PaintSeg::at` at the pixel's
// centre: the pressure there times the falloff.
fn segment(at: u32, cx: i32, cy: i32) -> f32 {
    let v = vec2<f32>(
        f32(cx - table(0u) - table(at)) + (0.5 - src_value(0u, at + 2u)),
        f32(cy - table(1u) - table(at + 1u)) + (0.5 - src_value(0u, at + 3u)),
    );
    let d = vec2<f32>(src_value(0u, at + 4u), src_value(0u, at + 5u));
    let dd = src_value(0u, at + 6u);
    var t = 0.0;
    if (dd > 0.0) {
        t = clamp(dot(v, d) / dd, 0.0, 1.0);
    }
    let q = v - t * d;
    let r = src_value(0u, at + 7u) + t * src_value(0u, at + 8u);
    if (r <= 0.0) {
        return 0.0;
    }
    var rho = 0.0;
    if (src0[8] == 0u) {
        let d2 = dot(q, q);
        if (d2 > r * r) {
            return 0.0;
        }
        rho = sqrt(d2) / r;
    } else {
        var turn = vec2<f32>(src_value(0u, at + 14u), src_value(0u, at + 15u));
        let change = vec2<f32>(src_value(0u, at + 16u), src_value(0u, at + 17u));
        if (change.x != 0.0 || change.y != 0.0) {
            turn = normalize(turn + t * change);
        }
        let along = dot(q, turn) / r;
        let across = (q.y * turn.x - q.x * turn.y) / r;
        if (src0[8] == 3u) {
            let side = vec2<f32>(f32(table(10u)), f32(table(13u)));
            let p = 0.5 * (vec2<f32>(along, across) * max(side.x, side.y) + side);
            if (p.x < 0.0 || p.y < 0.0 || p.x > side.x || p.y > side.y) {
                return 0.0;
            }
            let here = vec2<f32>(f32(cx - table(0u)), f32(cy - table(1u))) + 0.5;
            return src_value(0u, at + 9u) * tip_ink(p) * grain_kept(here);
        }
        rho = max(abs(along), abs(across) * select(1.0, 4.0, src0[8] == 2u));
        if (rho > 1.0) {
            return 0.0;
        }
    }
    let softness = src_value(0u, at + 12u);
    var f = 1.0;
    if (softness != 0.0) {
        let u = clamp((1.0 - rho) / softness, 0.0, 1.0);
        f = u * u * (3.0 - 2.0 * u);
    }
    return (src_value(0u, at + 9u) + t * src_value(0u, at + 10u)) * f;
}

// The strokes' coverage: the most of each stroke's segments, the strokes
// screened by their flow.
fn coverage(cx: i32, cy: i32) -> f32 {
    var m = 0.0;
    var best = 0.0;
    var stroke = 0xffffffffu;
    var flow = 0.0;
    let pairs = pairs_at(cx, cy);
    for (var k = pairs.x; k < pairs.y; k++) {
        let at = src0[k];
        if (src0[at + 13u] != stroke) {
            m += flow * best * (1.0 - m);
            best = 0.0;
            stroke = src0[at + 13u];
            flow = src_value(0u, at + 11u);
        }
        best = max(best, segment(at, cx, cy));
    }
    m += flow * best * (1.0 - m);
    return clamp(m, 0.0, 1.0);
}

