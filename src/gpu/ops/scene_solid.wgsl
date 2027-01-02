// Where a triangle of the card's (`scene_records.wgsl`) covers a sample, and
// how deep: by the one code in the render pass that decides it
// (`scene_card.wgsl`) and in the kernel that shades it (`scene.wgsl`). The
// includer gives `scene_word(i)`, the words of the view.
const SCENE_TRIANGLE: u32 = 19u;
const SCENE_CARD_RECORD: u32 = 31u;
const SCENE_TILE: u32 = 16u;
// What the card writes for its first record: a normal f32, so the word
// survives being read as one. 0 is no triangle.
const SCENE_ID: u32 = 0x40000001u;

fn scene_v(i: u32) -> f32 {
    return bitcast<f32>(scene_word(i));
}

fn scene_v3(i: u32) -> vec3<f32> {
    return vec3<f32>(scene_v(i), scene_v(i + 1u), scene_v(i + 2u));
}

// A triangle's edges: their slopes, their values at the tile's corner, and
// which of them own a sample that lies on them.
struct SceneEdges {
    x: vec3<f32>,
    y: vec3<f32>,
    corner: vec3<f32>,
    owns: u32,
}

// Whether the sample at `d`, its offset in the tile, is covered; if so `v`
// is the edges' values there. Out at the first edge that fails.
fn scene_covers(g: SceneEdges, d: vec2<f32>, v: ptr<function, vec3<f32>>) -> bool {
    for (var k = 0u; k < 3u; k++) {
        let at = g.x[k] * d.x + g.y[k] * d.y + g.corner[k];
        if (!(at > 0.0 || (at == 0.0 && ((g.owns >> k) & 1u) == 1u))) {
            return false;
        }
        (*v)[k] = at;
    }
    return true;
}

// The perspective-correct weights where a triangle's edges are `v` and its
// corners' 1 / w are `iw`, and what they were divided by.
fn scene_weights(iw: vec3<f32>, v: vec3<f32>) -> vec4<f32> {
    let w = v * iw;
    let sum = w.x + w.y + w.z;
    return vec4<f32>(w / sum, sum);
}

fn scene_card_corner(i: u32) -> vec4<f32> {
    return vec4<f32>(scene_v(i), scene_v(i + 1u), scene_v(i + 2u), scene_v(i + 3u));
}

// The edges of the card's record at `r` for the tile whose corner is `q`, as
// an entry's are made.
fn scene_card_edges(r: u32, q: vec2<f32>) -> SceneEdges {
    let s = select(-1.0, 1.0, (scene_word(r + 1u) & 1u) == 1u);
    var g = SceneEdges(vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0), 0u);
    for (var k = 0u; k < 3u; k++) {
        // The edge opposite corner `k`.
        let a = r + SCENE_TRIANGLE + 4u * ((k + 1u) % 3u);
        let b = r + SCENE_TRIANGLE + 4u * ((k + 2u) % 3u);
        let edge = scene_edge(scene_card_corner(a), scene_card_corner(b), q, s);
        g.corner[k] = edge.x;
        g.x[k] = edge.y;
        g.y[k] = edge.z;
        // The top-left rule (`raster::Edge::owns`).
        if (edge.y < 0.0 || (edge.y == 0.0 && edge.z > 0.0)) {
            g.owns |= 1u << k;
        }
    }
    return g;
}
