// The render pass that finds which triangle is at a sample (`card.rs`): three
// vertices a record of `words` (`scene_records.wgsl`), drawn with the view
// shifted so that the sample at `p[1..3]` inside a pixel falls on the pixel's
// centre, into a target of the view's size. It writes `SCENE_ID + record`.
//
// The hardware moves corners onto a grid of 1/256 pixel, so what it covers is
// not what the CPU covers. It decides nothing here: each triangle is drawn
// inside a slightly larger one (`around`), so that every sample it covers is
// asked about, and the fragment tests the sample itself with the kernel's own
// edges (`scene_solid.wgsl`) and writes the kernel's own depth. What the depth
// test then keeps is the nearest triangle that covers the sample, the earlier
// of two as near: the draws are in scene order and the test is strict.
//
// `p`: the records' first word; the sample's offset, x and y; the target's
// width and height; the depth's two (`DeviceCard::z`); 0 (`opaque`); the nearest
// depth there is, 0 in a flat view (`DeviceCard::near`).

@group(0) @binding(0) var<storage, read> p: array<u32>;
@group(0) @binding(1) var<storage, read> words: array<u32>;

// A value the compiler cannot see through (item 83).
fn opaque(x: f32) -> f32 {
    return bitcast<f32>(bitcast<u32>(x) ^ p[7]);
}

fn scene_word(i: u32) -> u32 {
    return words[i];
}

struct Corner {
    @builtin(position) at: vec4<f32>,
    @location(0) @interpolate(flat) record: u32,
}

// Corner `c` of a triangle that holds the one of corners `q` and everything
// within `reach` of it.
fn around(q: array<vec2<f32>, 3>, c: u32, reach: f32) -> vec2<f32> {
    var at = q;
    var long = 0u;
    var most = -1.0;
    for (var k = 0u; k < 3u; k++) {
        let l = length(at[(k + 1u) % 3u] - at[k]);
        if (l > most) {
            most = l;
            long = k;
        }
    }
    // Along the longest side and across it, whatever the triangle's shape.
    var along = vec2<f32>(1.0, 0.0);
    if (most > 0.0) {
        along = (at[(long + 1u) % 3u] - at[long]) / most;
    }
    let across = vec2<f32>(-along.y, along.x);
    let height = dot(at[(long + 2u) % 3u] - at[long], across);
    if (abs(height) > 1.0) {
        // Each side moved out, and the corner where its two then meet. The
        // triangle is a pixel high or more, so its sides are well apart.
        let side = sign(height);
        let to = at[(c + 1u) % 3u] - at[c];
        let back = at[c] - at[(c + 2u) % 3u];
        let n0 = side * vec2<f32>(back.y, -back.x) / length(back);
        let n1 = side * vec2<f32>(to.y, -to.x) / length(to);
        return at[c] + (n0 + n1) * (reach / (1.0 + dot(n0, n1)));
    }
    // Thin or small: half of a box twice as long and as wide as the one it
    // lies in, which stays as thin as it is.
    var low = vec2<f32>(0.0, 0.0);
    var high = low;
    for (var k = 0u; k < 3u; k++) {
        let d = at[k] - at[long];
        let s = vec2<f32>(dot(d, along), dot(d, across));
        low = min(low, s);
        high = max(high, s);
    }
    low -= reach;
    high += reach;
    let far = 2.0 * (high - low);
    let s = low + vec2<f32>(select(0.0, far.x, c == 1u), select(0.0, far.y, c == 2u));
    return at[long] + s.x * along + s.y * across;
}

// The target's pixel (x, y) where the hardware wants it.
fn placed(at: vec2<f32>) -> vec2<f32> {
    let size = vec2<f32>(bitcast<f32>(p[3]), bitcast<f32>(p[4]));
    return vec2<f32>(2.0, -2.0) * (at / size) + vec2<f32>(-1.0, 1.0);
}

@vertex
fn corner(@builtin(vertex_index) v: u32) -> Corner {
    let n = v / 3u;
    let r = p[0] + SCENE_CARD_RECORD * n;
    // Not drawn: its three corners are one point, which covers nothing.
    if ((words[r + 1u] & 4u) != 0u) {
        return Corner(vec4<f32>(0.0, 0.0, 0.0, 1.0), 0u);
    }
    var q: array<vec2<f32>, 3>;
    var largest = 0.0;
    for (var k = 0u; k < 3u; k++) {
        let at = r + SCENE_TRIANGLE + 4u * k;
        q[k] = vec2<f32>(scene_v(at), scene_v(at + 2u));
        largest = max(largest, max(abs(q[k].x), abs(q[k].y)));
    }
    // Four steps of the hardware's grid, and what f32 loses far out.
    let reach = 1.0 / 64.0 + largest / 1048576.0;
    // The sample on the pixel's centre.
    let inside = vec2<f32>(bitcast<f32>(p[1]), bitcast<f32>(p[2]));
    let at = around(q, v % 3u, reach) - inside + 0.5;
    return Corner(vec4<f32>(placed(at), 0.5, 1.0), n);
}

// The same with the hardware's own edges and depth (`FastPath::HardwareEdges`):
// each triangle as it is, its depth by what runs straight across the picture, the
// depth itself in a flat view and what goes as one over it in any other.
@vertex
fn corner_as_is(@builtin(vertex_index) v: u32) -> Corner {
    let n = v / 3u;
    let r = p[0] + SCENE_CARD_RECORD * n;
    if ((words[r + 1u] & 4u) != 0u) {
        return Corner(vec4<f32>(0.0, 0.0, 0.0, 1.0), 0u);
    }
    let k = r + SCENE_TRIANGLE + 4u * (v % 3u);
    let inside = vec2<f32>(bitcast<f32>(p[1]), bitcast<f32>(p[2]));
    let at = vec2<f32>(scene_v(k), scene_v(k + 2u)) - inside + 0.5;
    let depth = scene_v(r + 5u + v % 3u);
    let near = bitcast<f32>(p[8]);
    let flat_depth = (depth - bitcast<f32>(p[5])) * bitcast<f32>(p[6]);
    let z = select(flat_depth, 1.0 - near / depth, near > 0.0);
    return Corner(vec4<f32>(placed(at), clamp(z, 0.0, 1.0), 1.0), n);
}

@fragment
fn nearest_as_is(in: Corner) -> @location(0) u32 {
    return SCENE_ID + in.record;
}

// The same into a multisampled target of two halves a number, every sample it
// covers at once, each with its own depth.
@fragment
fn nearest_several(in: Corner) -> @location(0) vec2<u32> {
    let number = SCENE_ID + in.record;
    return vec2<u32>(number & 0xffffu, number >> 16u);
}

struct Seen {
    @location(0) number: u32,
    @builtin(frag_depth) depth: f32,
}

@fragment
fn nearest(in: Corner) -> Seen {
    let r = p[0] + SCENE_CARD_RECORD * in.record;
    let px = vec2<u32>(in.at.xy);
    let tile = px / SCENE_TILE * SCENE_TILE;
    let d = vec2<f32>(px - tile) + vec2<f32>(bitcast<f32>(p[1]), bitcast<f32>(p[2]));
    var v: vec3<f32>;
    if (!scene_covers(scene_card_edges(r, vec2<f32>(tile)), d, &v)) {
        discard;
    }
    let depth = dot(scene_weights(r, v).xyz, scene_v3(r + 5u));
    return Seen(SCENE_ID + in.record, (depth - bitcast<f32>(p[5])) * bitcast<f32>(p[6]));
}
