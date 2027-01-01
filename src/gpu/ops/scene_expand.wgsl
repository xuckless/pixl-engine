// `raster::device_view`'s boxes and tile entries, made where they are drawn
// from: one thread an entry. `dst` is a view's buffer (`raster::DeviceView`),
// whose boxes and entries are written here; `src0` is each triangle's
// `MADE_WORDS` (the edges it owns and its side; its pixel box; its corners from
// the view rectangle's corner, as double-singles), then the tiles' starts and
// the listed triangles.
//
// An edge is `raster::Edge`'s: from corner `a` to corner `b`,
// `x = -s (b.y - a.y)`, `y = s (b.x - a.x)`, its value at the tile's corner
// `y (q.y - a.y) + x (q.x - a.x)`, each rounded to f32 last. A pair holds 48
// bits of a corner, and the sums lose no more, so a value is within 1e-13 of
// `M = |y| (|q.y| + |a.y|) + |x| (|q.x| + |a.x|)` of f64's (coordinates up to
// 2^15 px), and a slope within 2^-47 of its corners' size: the CPU's f32, or
// one ulp off, but where f64's own value is the difference of nearly equal
// terms. A corner at an integer or half pixel is exact (`lo` 0), as are the
// sums and products of such: a sample exactly on an edge gives exactly 0 for
// both triangles that share it. At other coordinates such a sample is decided
// by the rounding of each triangle's own corner value, as the CPU's f32 words
// decide it; both triangles read the same words for the shared corners.

const SCENE_MADE: u32 = 17u;

fn scene_pair(i: u32) -> vec2<f32> {
    return vec2<f32>(bitcast<f32>(src0[i]), bitcast<f32>(src0[i + 1u]));
}

fn body(n: u32, _x: i32, _y: i32) {
    // The tile whose list holds entry `n`: the last that starts by it.
    let starts = scene_expand_starts();
    var k = 0u;
    var past = scene_expand_tiles();
    while (past - k > 1u) {
        let mid = (k + past) / 2u;
        if (src0[starts + 2u * mid] <= n) {
            k = mid;
        } else {
            past = mid;
        }
    }
    let tri = src0[scene_expand_listed() + n];
    let made = SCENE_MADE * tri;
    let sides = src0[made];
    let tile = vec2<u32>(k % scene_expand_across(), k / scene_expand_across()) * 16u;

    // The box's pixels, kept to the tile.
    var held = (sides & 7u) << 16u;
    for (var i = 0u; i < 4u; i++) {
        let first = select(tile.x, tile.y, i >= 2u);
        let pixel = clamp(i32(src0[made + 1u + i]) - i32(first), 0, 15);
        held |= u32(pixel) << (4u * i);
    }
    dst[scene_expand_boxes() + n] = bitcast<f32>(held);

    let at = scene_expand_entries() + 10u * n;
    dst[at] = bitcast<f32>(tri);
    // Its back is seen where its area is positive.
    let s = select(-1.0, 1.0, (sides & 8u) != 0u);
    let q = vec2<f32>(tile);
    for (var e = 0u; e < 3u; e++) {
        // The edge opposite corner `e`.
        let a = made + 5u + 4u * ((e + 1u) % 3u);
        let b = made + 5u + 4u * ((e + 2u) % 3u);
        let ax = scene_pair(a);
        let ay = scene_pair(a + 2u);
        let x = ds_add(scene_pair(b + 2u), -ay) * -s;
        let y = ds_add(scene_pair(b), -ax) * s;
        let dx = ds_add(vec2<f32>(q.x, 0.0), -ax);
        let dy = ds_add(vec2<f32>(q.y, 0.0), -ay);
        dst[at + 1u + e] = ds_add(ds_mul(y, dy), ds_mul(x, dx)).x;
        dst[at + 4u + 2u * e] = x.x;
        dst[at + 5u + 2u * e] = y.x;
    }
}
