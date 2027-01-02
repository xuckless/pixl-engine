// `raster::TileCx::tile` for the coverage samples of each pixel, transcribed:
// one dispatch takes all of a view's. A triangle's edges are planes over the
// pixel's offset inside its 16-pixel tile, their constants made for the tile
// in f64, so an f32 edge near a sample is told from it as f64 tells it. Each
// entry of a tile's lists holds the box of the triangle's pixels in the tile,
// so a pixel outside it reads no more, then the edges, so coverage is settled
// before the triangle's record is read. The nearest `Opaque` or `Mask`
// fragment of every sample is found first, in the tile's solid list; the
// `Blend` ones in front of it are then taken farthest first (equal depths in scene order), each
// found by a pass over the tile's blended list, so no fragment is stored. A
// shadow map is drawn the same way, its depths kept in `tmp`, map after map;
// kept maps are copied there, and copied out, by the encoder.
// A triangle's normals and texture points are in `src2`, the scene's table,
// but for a clipped one's, which are with the view's words.
//
// The card's triangles (`scene_card()` records of them, none where it draws
// nothing): their records, `SCENE_CARD_RECORD` words each from
// `scene_records()` in `src1`, and in `tmp` from `scene_ids()` a plane a sample,
// `scene_stride()` words a row, holding the nearest of them that covers it
// (`scene_card.wgsl`, which tests the sample by this kernel's own code).
//
// A traced reflection is `reflections.rs` and `TileCx::along`, the tree and its
// triangles in `src0`. A ray's hit is shaded as a fragment but traces nothing:
// WGSL has no recursion.
//
// Builds (`spec::Build`) leave out what the scene at hand cannot take, so the
// first picture waits for a smaller kernel: `WHOLE` is the rays and the wide
// filters, `TEXTURES` every material's maps, `EFFECTS` shadows and
// environments, `BLENDED` see-through surfaces: without it a sample is the
// nearest solid's fragment, or what lies behind. `DEPTH_ONLY` is a shadow map or
// `SceneDepth` (modes 1 and 3): `body` then returns as soon as the walk has its
// depth, and since that branch is a constant the driver drops what follows it,
// and with it the surfaces', lights' and rays' functions, which nothing else
// calls. A mask still reads its material's alpha, so its textures stay.

// Where a material's textures begin, fifteen words each (the texels' place,
// shape and reading; the two rows that take a corner's coordinates to texels;
// which set): the base colour's, the metallic-roughness, normal, occlusion and
// emissive maps', then how strongly the normals bend and the occlusion darkens.
const SCENE_BASE: u32 = 12u;
const SCENE_STEER: u32 = 27u;
const SCENE_NORMAL: u32 = 42u;
const SCENE_OPEN: u32 = 57u;
const SCENE_GLOW: u32 = 72u;
const SCENE_BEND: u32 = 87u;
const SCENE_DARKEN: u32 = 88u;
const SCENE_VIEW: u32 = 17u;
const SCENE_AROUND: u32 = 43u;
const SCENE_BOX: u32 = 8u;
const SCENE_FACE: u32 = 33u;
const SCENE_LIGHT: u32 = 16u;
// A list entry: its triangle; its edges' values at the tile's corner; their
// slopes, x then y. The entries' boxes lie by themselves, a word each, since a
// walk reads every one of them and few entries: the box of its pixels in the
// tile (four bits each: first and last across, first and last down) and, from
// bit 16, which edges it owns.
const SCENE_ENTRY: u32 = 10u;
const SCENE_PI: f32 = 3.14159265358979;
// No list entry.
const SCENE_NONE: u32 = 0xffffffffu;

fn scene_m(i: u32) -> f32 {
    return bitcast<f32>(src0[i]);
}

fn scene_word(i: u32) -> u32 {
    return src1[i];
}

struct Hit {
    tri: u32, // its record's first word
    mat: u32, // its material's
    dx: vec3<f32>, // its edges' slopes, x and y; none for a ray's
    dy: vec3<f32>,
    w: vec3<f32>, // perspective-correct
    sum: f32,
    depth: f32,
    back: bool, // its back is seen
    // Met by a ray: the record is in `src0`, its corners where a view's are.
    traced: bool,
    normals: u32, // their first word; its texture points follow them
    tabled: bool, // they are in the scene's table, `src2`
}

fn scene_t(h: Hit, k: u32) -> f32 {
    if (h.traced) {
        return scene_m(h.tri + k);
    }
    return scene_v(h.tri + k);
}

fn scene_t3(h: Hit, k: u32) -> vec3<f32> {
    return vec3<f32>(scene_t(h, k), scene_t(h, k + 1u), scene_t(h, k + 2u));
}

// Word `k` of the hit's normals and texture points.
fn scene_f(h: Hit, k: u32) -> f32 {
    if (h.traced) {
        return scene_m(h.normals + k);
    }
    if (h.tabled) {
        return bitcast<f32>(src2[h.normals + k]);
    }
    return scene_v(h.normals + k);
}

// The normal of corner `k`.
fn scene_n(h: Hit, k: u32) -> vec3<f32> {
    return vec3<f32>(scene_f(h, 3u * k), scene_f(h, 3u * k + 1u), scene_f(h, 3u * k + 2u));
}

// Whether entry `e`'s box holds the tile's pixel `p`: no sample of another
// pixel is its triangle's.
fn scene_boxed(e: u32, p: vec2<u32>) -> bool {
    let b = src1[scene_boxes() + e];
    return p.x >= (b & 15u) && p.x <= ((b >> 4u) & 15u) && p.y >= ((b >> 8u) & 15u) && p.y <= ((b >> 12u) & 15u);
}

// An entry's edges, read once for all of a pixel's samples.
fn scene_edges(e: u32) -> SceneEdges {
    let at = scene_entries() + SCENE_ENTRY * e;
    return SceneEdges(
        vec3<f32>(scene_v(at + 4u), scene_v(at + 6u), scene_v(at + 8u)),
        vec3<f32>(scene_v(at + 5u), scene_v(at + 7u), scene_v(at + 9u)),
        scene_v3(at + 1u),
        src1[scene_boxes() + e] >> 16u,
    );
}

// The edges' values at `d`, a sample known to be covered.
fn scene_values(g: SceneEdges, d: vec2<f32>) -> vec3<f32> {
    return g.x * d.x + g.y * d.y + g.corner;
}

// The first word of record `i`, of the listed triangles'.
fn scene_record(i: u32) -> u32 {
    return scene_lights() * SCENE_LIGHT + i * SCENE_TRIANGLE;
}

// The triangle of the record at `t` where its edges `g` are `v`.
fn scene_hit(t: u32, g: SceneEdges, v: vec3<f32>) -> Hit {
    let flags = src1[t + 1u];
    let w = scene_weights(t, v);
    let at = w.xyz;
    let back = (flags & 1u) == 1u;
    let tabled = (flags & 2u) == 0u;
    return Hit(t, src1[t], g.x, g.y, at, w.w, dot(at, scene_v3(t + 5u)), back, false, src1[t + 17u], tabled);
}

// Whether a solid hit at `depth`, the scene's triangle `number`, stands before
// the one held: nearer, or as near and earlier.
fn scene_nearer(depth: f32, number: u32, found: bool, held: f32, at: u32) -> bool {
    return !found || depth < held || (depth == held && number < at);
}

// The texel at (x, y) of the picture from word `first`, `w` texels a row of
// `stride` words: its `ch` channels, and its alpha where it has one, else 1.
fn scene_texel(first: u32, w: u32, stride: u32, ch: u32, has_alpha: bool, x: i32, y: i32) -> vec4<f32> {
    let o = first + (u32(y) * w + u32(x)) * stride;
    // No component by a number: a vector so indexed leaves the registers.
    var v = vec4<f32>(scene_m(o), 0.0, 0.0, 1.0);
    if (ch == 3u) {
        v.y = scene_m(o + 1u);
        v.z = scene_m(o + 2u);
    }
    if (has_alpha) {
        v.w = scene_m(o + ch);
    }
    return v;
}

// Bilinear's two weights on one axis where it is not widened, normalised as
// `gather_axis` does: `first` is the first tap of the sample at `s`.
fn scene_tent(s: f32, first: i32) -> vec2<f32> {
    let a = gather_weight(1u, s - f32(first));
    let b = gather_weight(1u, s - f32(first + 1));
    let sum = a + b;
    return vec2<f32>(a / sum, b / sum);
}

// Whether every texel read at `at` is clear, told by the marks of their blocks
// (`scene_clear.wgsl`), which lie after the texels; false where the reading
// spans more than two blocks an axis, which is not looked into.
fn scene_clear(m: u32, at: vec2<f32>, scale: vec2<f32>, hi: vec2<i32>) -> bool {
    let kernel = src0[m + 5u];
    let reach = vec2<i32>(gather_reach(kernel, scale.x), gather_reach(kernel, scale.y));
    let middle = vec2<i32>(floor(at - 0.5));
    let a = vec2<u32>(clamp(middle - reach + 1, vec2<i32>(0, 0), hi)) / 8u;
    let b = vec2<u32>(clamp(middle + reach, vec2<i32>(0, 0), hi)) / 8u;
    if (any(b - a > vec2<u32>(1u, 1u))) {
        return false;
    }
    let w = src0[m + 1u];
    let marks = src0[m] + w * src0[m + 2u] * src0[m + 3u];
    let across = (w + 7u) / 8u;
    let top = marks + a.y * across;
    let low = marks + b.y * across;
    return (src0[top + a.x] | src0[top + b.x] | src0[low + a.x] | src0[low + b.x]) == 0u;
}

// `warp::PointSampler` on the texture whose words are at `m`: straight
// colour, alpha.
fn scene_sample(m: u32, at: vec2<f32>, scale: vec2<f32>) -> vec4<f32> {
    let first_word = src0[m];
    let w = src0[m + 1u];
    let hi = vec2<i32>(i32(w) - 1, i32(src0[m + 2u]) - 1);
    let stride = src0[m + 3u];
    let has_alpha = src0[m + 4u] != 0u;
    let ch = select(stride, stride - 1u, has_alpha);
    let kernel = src0[m + 5u];
    var c: vec4<f32>;
    if (kernel == 0u) {
        let x = clamp(i32(floor(at.x)), 0, hi.x);
        let y = clamp(i32(floor(at.y)), 0, hi.y);
        c = scene_texel(first_word, w, stride, ch, has_alpha, x, y);
        if (has_alpha && c.w > GATHER_EPSILON) {
            c = vec4<f32>(c.xyz / c.w, c.w);
        }
    } else {
        if (src0[m + 4u] == 2u && scene_clear(m, at, scale, hi)) {
            return vec4<f32>(0.0, 0.0, 0.0, 0.0);
        }
        var sum = vec4<f32>(0.0, 0.0, 0.0, 0.0);
        if (kernel == 1u && all(scale <= vec2<f32>(GATHER_WIDEN_ABOVE, GATHER_WIDEN_ABOVE))) {
            // A texture at about its own size, or larger: two taps an axis.
            let s = at - 0.5;
            let first = vec2<i32>(floor(s));
            let low = clamp(first, vec2<i32>(0, 0), hi);
            let high = clamp(first + 1, vec2<i32>(0, 0), hi);
            let wx = scene_tent(s.x, first.x);
            let wy = scene_tent(s.y, first.y);
            let top = wx.x * scene_texel(first_word, w, stride, ch, has_alpha, low.x, low.y)
                + wx.y * scene_texel(first_word, w, stride, ch, has_alpha, high.x, low.y);
            let bottom = wx.x * scene_texel(first_word, w, stride, ch, has_alpha, low.x, high.y)
                + wx.y * scene_texel(first_word, w, stride, ch, has_alpha, high.x, high.y);
            sum = wy.x * top + wy.y * bottom;
        } else if (kernel == 1u) {
            // Bilinear made smaller: each weight worked out where it is used
            // (`gather_tent_group`), which costs less than a table of them.
            let f = vec2<f32>(gather_widening(scale.x), gather_widening(scale.y));
            let s = at - 0.5;
            let taps = gather_tent_taps(s, f);
            let first = taps.xy;
            let n = taps.zw;
            let across = gather_tent_sum(s.x, first.x, n.x, f.x);
            let down = gather_tent_sum(s.y, first.y, n.y, f.y);
            for (var j = 0; j < n.y; j++) {
                let y = clamp(first.y + j, 0, hi.y);
                var line = vec4<f32>(0.0, 0.0, 0.0, 0.0);
                for (var i = 0; i < n.x; i++) {
                    let x = clamp(first.x + i, 0, hi.x);
                    let wx = gather_weight(1u, (s.x - f32(first.x + i)) / f.x) / across;
                    line += wx * scene_texel(first_word, w, stride, ch, has_alpha, x, y);
                }
                sum += gather_weight(1u, (s.y - f32(first.y + j)) / f.y) / down * line;
            }
        } else if (WHOLE) {
            var wx: array<f32, 48>;
            var wy: array<f32, 48>;
            let ax = gather_axis(kernel, at.x - 0.5, scale.x, &wx);
            let ay = gather_axis(kernel, at.y - 0.5, scale.y, &wy);
            for (var j = 0; j < ay.n; j++) {
                let y = clamp(ay.first + j, 0, hi.y);
                var line = vec4<f32>(0.0, 0.0, 0.0, 0.0);
                for (var i = 0; i < ax.n; i++) {
                    let x = clamp(ax.first + i, 0, hi.x);
                    line += wx[i] * scene_texel(first_word, w, stride, ch, has_alpha, x, y);
                }
                sum += wy[j] * line;
            }
        }
        c = vec4<f32>(sum.xyz, 1.0);
        if (has_alpha) {
            let straight = select(vec3<f32>(0.0, 0.0, 0.0), sum.xyz / sum.w, sum.w >= GATHER_UNPREMULTIPLY_FLOOR);
            c = vec4<f32>(straight, clamp(sum.w, 0.0, 1.0));
        }
    }
    if (ch == 1u) {
        return vec4<f32>(c.x, c.x, c.x, c.w);
    }
    return c;
}

fn scene_wrap(v: f32, len: f32, mode: u32) -> f32 {
    switch mode {
        case 0u: {
            return v;
        }
        case 1u: {
            return v - len * floor(v / len);
        }
        default: {
            let m = v - 2.0 * len * floor(v / (2.0 * len));
            return select(m, 2.0 * len - m, m > len);
        }
    }
}

// Corner `k` of the hit's triangle in the set the texture at `m` reads, scaled and
// turned into its texels but not yet moved.
fn scene_turned(h: Hit, m: u32, k: u32) -> vec2<f32> {
    let at = 9u + 4u * k + 2u * (src0[m + 14u] & 1u);
    let p = vec2<f32>(scene_f(h, at), scene_f(h, at + 1u));
    return vec2<f32>(
        scene_m(m + 8u) * p.x + scene_m(m + 9u) * p.y,
        scene_m(m + 11u) * p.x + scene_m(m + 12u) * p.y,
    );
}

// That corner where it is read (`raster::coordinates`, in texels).
fn scene_corner(h: Hit, m: u32, k: u32) -> vec2<f32> {
    return scene_turned(h, m, k) + vec2<f32>(scene_m(m + 10u), scene_m(m + 13u));
}

// The picture from word `first`, `size` texels, bilinearly at `at`, its
// colour premultiplied as it is held.
fn scene_level(first: u32, size: vec2<u32>, stride: u32, ch: u32, has_alpha: bool, at: vec2<f32>) -> vec4<f32> {
    let hi = vec2<i32>(size) - 1;
    let s = at - 0.5;
    let low = vec2<i32>(floor(s));
    let part = s - vec2<f32>(low);
    let a = clamp(low, vec2<i32>(0, 0), hi);
    let b = clamp(low + 1, vec2<i32>(0, 0), hi);
    let top = mix(
        scene_texel(first, size.x, stride, ch, has_alpha, a.x, a.y),
        scene_texel(first, size.x, stride, ch, has_alpha, b.x, a.y),
        part.x,
    );
    let bottom = mix(
        scene_texel(first, size.x, stride, ch, has_alpha, a.x, b.y),
        scene_texel(first, size.x, stride, ch, has_alpha, b.x, b.y),
        part.x,
    );
    return mix(top, bottom, part.y);
}

// `FastPath::MipTextures`: the texture at `m` read trilinearly, at `at` in its
// own texels, `scale` of them a pixel; its levels after the first lie from word
// `levels`, each half the one before.
fn scene_trilinear(m: u32, levels: u32, at: vec2<f32>, scale: vec2<f32>) -> vec4<f32> {
    let whole = vec2<u32>(src0[m + 1u], src0[m + 2u]);
    let stride = src0[m + 3u];
    let has_alpha = src0[m + 4u] != 0u;
    let ch = select(stride, stride - 1u, has_alpha);
    let level = max(log2(max(max(scale.x, scale.y), 1.0)), 0.0);
    let near = u32(level);
    let part = level - f32(near);
    var first = src0[m];
    var after = levels;
    var size = whole;
    // The level `near` down, or the last.
    for (var k = 0u; k < near && (size.x > 1u || size.y > 1u); k++) {
        first = after;
        size = max(size / 2u, vec2<u32>(1u, 1u));
        after += size.x * size.y * stride;
    }
    var sum = scene_level(first, size, stride, ch, has_alpha, at * vec2<f32>(size) / vec2<f32>(whole));
    if (part > 0.0 && (size.x > 1u || size.y > 1u)) {
        let half_size = max(size / 2u, vec2<u32>(1u, 1u));
        let coarser = scene_level(after, half_size, stride, ch, has_alpha, at * vec2<f32>(half_size) / vec2<f32>(whole));
        sum = mix(sum, coarser, part);
    }
    var c = vec4<f32>(sum.xyz, 1.0);
    if (has_alpha) {
        let straight = select(vec3<f32>(0.0, 0.0, 0.0), sum.xyz / sum.w, sum.w >= GATHER_UNPREMULTIPLY_FLOOR);
        c = vec4<f32>(straight, clamp(sum.w, 0.0, 1.0));
    }
    if (ch == 1u) {
        return vec4<f32>(c.x, c.x, c.x, c.w);
    }
    return c;
}

// The texture whose words are `place` past its material's at a fragment
// (`raster::texture_at`); white where there is none.
fn scene_texture(h: Hit, place: u32) -> vec4<f32> {
    let m = h.mat + place;
    if (!TEXTURES || src0[m + 1u] == 0u) {
        return vec4<f32>(1.0, 1.0, 1.0, 1.0);
    }
    let t = h.tri;
    let size = vec2<f32>(f32(src0[m + 1u]), f32(src0[m + 2u]));
    let a = scene_corner(h, m, 0u);
    let b = scene_corner(h, m, 1u);
    let c = scene_corner(h, m, 2u);
    let u = vec3<f32>(a.x, b.x, c.x);
    let v = vec3<f32>(a.y, b.y, c.y);
    // A ray reads textures at their own texels: it has no next pixel. Nearest
    // (kernel 0) reads no scale.
    var scale = vec2<f32>(1.0, 1.0);
    if (!h.traced && src0[m + 5u] != 0u) {
        let iw = scene_v3(t + 2u);
        // The weights a pixel right and a pixel down, less these: worked out
        // as the change itself.
        let px = h.dx * iw;
        let py = h.dy * iw;
        let sx = px.x + px.y + px.z;
        let sy = py.x + py.y + py.z;
        let wx = (px - h.w * sx) / (h.sum + sx);
        let wy = (py - h.w * sy) / (h.sum + sy);
        scale = vec2<f32>(length(vec2<f32>(dot(wx, u), dot(wy, u))), length(vec2<f32>(dot(wx, v), dot(wy, v))));
        // Not finite is 1, as the CPU's.
        scale = select(vec2<f32>(1.0, 1.0), scale, scale < vec2<f32>(3.4e38, 3.4e38));
    }
    let at = vec2<f32>(
        scene_wrap(dot(h.w, u), size.x, src0[m + 6u]),
        scene_wrap(dot(h.w, v), size.y, src0[m + 7u]),
    );
    // A texture with levels states where they begin; a ray reads its own
    // texels.
    let levels = src0[m + 14u] >> 1u;
    if (FAST && levels != 0u && !h.traced) {
        return scene_trilinear(m, levels, at, scale);
    }
    return scene_sample(m, at, scale);
}

// The material's colour and alpha at a fragment (`raster::surface_colour`).
fn scene_colour(h: Hit) -> vec4<f32> {
    let m = h.mat;
    let base = vec4<f32>(scene_m(m), scene_m(m + 1u), scene_m(m + 2u), scene_m(m + 3u));
    return base * scene_texture(h, SCENE_BASE);
}

fn scene_unit(v: vec3<f32>) -> vec3<f32> {
    let l = length(v);
    return select(v, v / l, l > 0.0);
}

// glTF's window of a light `d` away, `reach` its distance (0: unbounded).
fn scene_window(reach: f32, d: f32) -> f32 {
    if (reach == 0.0) {
        return 1.0;
    }
    let r = d / reach;
    return clamp(1.0 - r * r * r * r, 0.0, 1.0);
}

// `raster::bent`: `n` bent by the tangent-space `map`, whose words are at `m`.
// Texture points may be in any positive scale along each axis: only their
// directions count. The offset is left out, where f32 would lose a difference.
fn scene_bent(h: Hit, m: u32, n: vec3<f32>, map: vec3<f32>, scale: f32) -> vec3<f32> {
    let e1 = scene_t3(h, 11u) - scene_t3(h, 8u);
    let e2 = scene_t3(h, 14u) - scene_t3(h, 8u);
    let first = scene_turned(h, m, 0u);
    let d1 = scene_turned(h, m, 1u) - first;
    let d2 = scene_turned(h, m, 2u) - first;
    let turn = d1.x * d2.y - d2.x * d1.y;
    if (turn == 0.0) {
        return n;
    }
    let right = (e1 * d2.y - e2 * d1.y) * sign(turn);
    let below = (e2 * d1.x - e1 * d2.x) * sign(turn);
    let across = scene_unit(right - n * dot(right, n));
    let down = scene_unit(below - n * dot(below, n));
    let tilt = 2.0 * map - 1.0;
    return scene_unit(across * tilt.x * scale - down * tilt.y * scale + n * tilt.z);
}

// `shadow::Shadow::open`: how much of light `k` reaches `at`, facing `n`.
fn scene_open(k: u32, at: vec3<f32>, n: vec3<f32>) -> f32 {
    if (!EFFECTS || scene_shadows() == 0u) {
        return 1.0;
    }
    let maps = scene_shadows() + 2u * k;
    let views = scene_shadows() + 2u * scene_lights();
    let size = i32(scene_size());
    for (var map = src1[maps]; map < src1[maps] + src1[maps + 1u]; map++) {
        let r = views + map * SCENE_VIEW;
        let near = scene_v(r + 15u);
        let deep = src1[r + 16u] == 1u;
        let focal = scene_v(r + 12u);
        let far = -(dot(scene_v3(r + 8u), at) + scene_v(r + 11u));
        if (!(far >= near)) {
            continue;
        }
        let texel = select(1.0, far, deep) / focal;
        let lift = scene_bias() + texel * f32(1u + scene_softness());
        let p = at + n * lift;
        let q = vec3<f32>(
            dot(scene_v3(r), p) + scene_v(r + 3u),
            dot(scene_v3(r + 4u), p) + scene_v(r + 7u),
            -(dot(scene_v3(r + 8u), p) + scene_v(r + 11u)),
        );
        let reach = focal / select(1.0, q.z, deep);
        let x = scene_v(r + 13u) + q.x * reach;
        let y = scene_v(r + 14u) - q.y * reach;
        if (!(x >= 0.0 && y >= 0.0 && x < f32(size) && y < f32(size))) {
            continue;
        }
        let soft = i32(scene_softness());
        var clear = 0;
        for (var j = -soft; j <= soft; j++) {
            for (var i = -soft; i <= soft; i++) {
                let u = i32(x) + i;
                let v = i32(y) + j;
                if (u < 0 || v < 0 || u >= size || v >= size) {
                    clear += 1;
                } else if (tmp[map * scene_size() * scene_size() + u32(v * size + u)] >= q.z) {
                    clear += 1;
                }
            }
        }
        let side = 2 * soft + 1;
        return f32(clear) / f32(side * side);
    }
    return 1.0;
}

// `environment::Map::read` of the `w` × `h` texels from word `first`.
fn scene_toward(first: u32, w: i32, h: i32, d: vec3<f32>) -> vec3<f32> {
    let turned = select(atan2(d.x, -d.z), SCENE_PI, d.x == 0.0 && d.z == 0.0);
    let x = (turned / (2.0 * SCENE_PI) + 0.5) * f32(w) - 0.5;
    let y = acos(clamp(d.y, -1.0, 1.0)) / SCENE_PI * f32(h) - 0.5;
    let c = vec2<i32>(i32(floor(x)), i32(floor(y)));
    let part = vec2<f32>(x - floor(x), y - floor(y));
    var rows: array<vec3<f32>, 2>;
    for (var j = 0; j < 2; j++) {
        let row = clamp(c.y + j, 0, h - 1) * w;
        let a = first + 3u * u32(row + (c.x + w) % w);
        let b = first + 3u * u32(row + (c.x + 1 + w) % w);
        let left = vec3<f32>(scene_m(a), scene_m(a + 1u), scene_m(a + 2u));
        let right = vec3<f32>(scene_m(b), scene_m(b + 1u), scene_m(b + 2u));
        rows[j] = left + (right - left) * part.x;
    }
    return rows[0] + (rows[1] - rows[0]) * part.y;
}

// Map `k` of environment `e`: 0 the sharp one, then the blurred.
fn scene_map(e: u32, k: u32, d: vec3<f32>) -> vec3<f32> {
    if (k == 0u) {
        return scene_toward(src0[e + 36u], i32(src0[e + 37u]), i32(src0[e + 38u]), d);
    }
    let w = src0[e + 40u];
    let h = src0[e + 41u];
    return scene_toward(src0[e + 39u] + (k - 1u) * w * h * 3u, i32(w), i32(h), d);
}

// The world way `d` in environment `e`'s frame, unit.
fn scene_turn(e: u32, d: vec3<f32>) -> vec3<f32> {
    let rx = vec3<f32>(scene_m(e), scene_m(e + 1u), scene_m(e + 2u));
    let ry = vec3<f32>(scene_m(e + 3u), scene_m(e + 4u), scene_m(e + 5u));
    let rz = vec3<f32>(scene_m(e + 6u), scene_m(e + 7u), scene_m(e + 8u));
    return scene_unit(vec3<f32>(dot(rx, d), dot(ry, d), dot(rz, d)));
}

// `environment::split_sum`: the scale and offset of the mirrored light.
fn scene_fit(n_v: f32, roughness: f32) -> vec2<f32> {
    let r = vec4<f32>(1.0 - roughness, 0.0425 - 0.0275 * roughness, 1.04 - 0.572 * roughness, 0.022 * roughness - 0.04);
    let glance = min(r.x * r.x, exp2(-9.28 * n_v)) * r.x + r.y;
    return vec2<f32>(r.z - 1.04 * glance, r.w + 1.04 * glance);
}

// A point of a surface, ready to light (`shade::Surface`).
struct SceneSurface {
    at: vec3<f32>,
    n: vec3<f32>,
    v: vec3<f32>,
    base: vec3<f32>,
    metallic: f32,
    roughness: f32,
    glow: vec3<f32>,
    open: f32,
    // Whether the lights' shadows fall on it (a material's word 6 is 2 where
    // none do).
    shadowed: bool,
}

// What environment `e` sends back of the light all round: its mirrored part
// only where the surface is not `traced`.
fn scene_around_light(e: u32, n: vec3<f32>, off: vec3<f32>, roughness: f32, diffuse: vec3<f32>, mirrored: vec3<f32>, traced: bool) -> vec3<f32> {
    let d = scene_turn(e, n);
    var h = array<f32, 9>(
        0.28209479,
        0.48860251 * d.y,
        0.48860251 * d.z,
        0.48860251 * d.x,
        1.09254843 * d.x * d.y,
        1.09254843 * d.y * d.z,
        0.31539157 * (3.0 * d.z * d.z - 1.0),
        1.09254843 * d.x * d.z,
        0.54627422 * (d.x * d.x - d.y * d.y),
    );
    var soft = vec3<f32>(0.0, 0.0, 0.0);
    for (var k = 0u; k < 9u; k++) {
        let at = e + 9u + 3u * k;
        soft += h[k] * vec3<f32>(scene_m(at), scene_m(at + 1u), scene_m(at + 2u));
    }
    soft = max(soft, vec3<f32>(0.0, 0.0, 0.0));
    if (traced) {
        return diffuse * soft;
    }
    let mirror = scene_turn(e, off);
    // The maps stand at a fifth of roughness each, the sharp one at 0.
    let place = roughness * 5.0;
    let k = min(u32(place), 5u);
    var back = scene_map(e, k, mirror);
    if (k < 5u) {
        back += (scene_map(e, k + 1u, mirror) - back) * (place - f32(k));
    }
    return diffuse * soft + mirrored * back;
}

// The surface at a hit, seen from the point `eye`, or everywhere along it;
// every point relative to the views' one origin.
fn scene_surface(h: Hit, base: vec3<f32>, eye: vec3<f32>, from_point: bool) -> SceneSurface {
    let m = h.mat;
    let at = h.w.x * scene_t3(h, 8u) + h.w.y * scene_t3(h, 11u) + h.w.z * scene_t3(h, 14u);
    var n = scene_unit(h.w.x * scene_n(h, 0u) + h.w.y * scene_n(h, 1u) + h.w.z * scene_n(h, 2u));
    if (TEXTURES && src0[m + SCENE_NORMAL + 1u] != 0u) {
        n = scene_bent(h, m + SCENE_NORMAL, n, scene_texture(h, SCENE_NORMAL).xyz, scene_m(m + SCENE_BEND));
    }
    if (h.back) {
        n = -n;
    }
    let v = select(eye, scene_unit(eye - at), from_point);
    let steer = scene_texture(h, SCENE_STEER);
    let metallic = clamp(scene_m(m + 7u) * steer.z, 0.0, 1.0);
    let roughness = clamp(scene_m(m + 8u) * steer.y, 0.0, 1.0);
    let open = 1.0 + scene_m(m + SCENE_DARKEN) * (clamp(scene_texture(h, SCENE_OPEN).x, 0.0, 1.0) - 1.0);
    let glow = vec3<f32>(scene_m(m + 9u), scene_m(m + 10u), scene_m(m + 11u)) * scene_texture(h, SCENE_GLOW).xyz;
    return SceneSurface(at, n, v, base, metallic, roughness, glow, open, src0[m + 6u] == 1u);
}

// `shade::shade`: `seen` is what the surface mirrors where it is `traced`.
fn scene_shade(s: SceneSurface, traced: bool, seen: vec3<f32>) -> vec3<f32> {
    let at = s.at;
    let n = s.n;
    let v = s.v;
    let base = s.base;
    let metallic = s.metallic;
    let roughness = s.roughness;
    let open = s.open;
    let diffuse = base * (1.0 - metallic);
    let f0 = 0.04 + (base - 0.04) * metallic;
    let alpha = max(roughness * roughness, 1e-3);
    let a2 = alpha * alpha;
    let n_v = max(dot(n, v), 1e-4);
    var out = vec3<f32>(0.0, 0.0, 0.0);
    for (var k = 0u; k < scene_lights(); k++) {
        let l = k * SCENE_LIGHT;
        let kind = src1[l];
        let colour = scene_v3(l + 1u);
        var e = scene_v(l + 10u);
        if (kind == 0u) {
            out += diffuse * e * colour * open;
            continue;
        }
        var to_light = scene_v3(l + 4u);
        if (kind >= 2u) {
            let d = to_light - at;
            let d2 = max(dot(d, d), 1e-12);
            to_light = scene_unit(d);
            e = e / d2 * scene_window(scene_v(l + 11u), sqrt(d2));
            if (kind == 3u) {
                let cone = clamp(-dot(scene_v3(l + 7u), to_light) * scene_v(l + 12u) + scene_v(l + 13u), 0.0, 1.0);
                e *= cone * cone;
            }
        }
        let n_l = dot(n, to_light);
        if (n_l <= 0.0 || e <= 0.0) {
            continue;
        }
        if (s.shadowed) {
            e *= scene_open(k, at, n);
        }
        if (e <= 0.0) {
            continue;
        }
        let half_way = scene_unit(to_light + v);
        let n_h = max(dot(n, half_way), 0.0);
        let v_h = max(dot(v, half_way), 0.0);
        // 1 − (n·h)² as |n × h|²: a sharp highlight's difference of two
        // numbers near 1 would lose it in f32.
        let across = cross(n, half_way);
        let spread = select(1.0 - n_h * n_h, dot(across, across), n_h > 0.0) + n_h * n_h * a2;
        let d = a2 / (SCENE_PI * spread * spread);
        let vis = 0.5 / (n_l * sqrt(n_v * n_v * (1.0 - a2) + a2) + n_v * sqrt(n_l * n_l * (1.0 - a2) + a2));
        let s = 1.0 - v_h;
        let f = f0 + (1.0 - f0) * (s * s * s * s * s);
        out += ((1.0 - f) * diffuse / SCENE_PI + f * d * vis) * e * n_l * colour;
    }
    // 203 cd/m² is 1.0.
    out = out / 203.0 + s.glow;
    let fit = scene_fit(n_v, roughness);
    let mirrored = f0 * fit.x + fit.y;
    let off = 2.0 * n_v * n - v;
    for (var k = 0u; EFFECTS && k < scene_environments(); k++) {
        let e = scene_around() + k * SCENE_AROUND;
        out += scene_around_light(e, n, off, roughness, diffuse, mirrored, traced) * open;
    }
    if (traced) {
        out += mirrored * seen * open;
    }
    return out;
}

struct SceneMet {
    found: bool,
    t: f32,
    face: u32, // its number among the scene's triangles
    record: u32,
    w: vec3<f32>,
    back: bool,
}

// Where the ray meets box `k`, and 1 where that is no farther than `limit`.
fn scene_enters(k: u32, origin: vec3<f32>, inverse_way: vec3<f32>, limit: f32) -> vec2<f32> {
    let b = scene_tree() + k * SCENE_BOX;
    let a = (vec3<f32>(scene_m(b), scene_m(b + 1u), scene_m(b + 2u)) - origin) * inverse_way;
    let z = (vec3<f32>(scene_m(b + 4u), scene_m(b + 5u), scene_m(b + 6u)) - origin) * inverse_way;
    let low = min(a, z);
    let high = max(a, z);
    let near = max(max(low.x, low.y), max(low.z, 0.0));
    let far = min(min(high.x, high.y), min(high.z, limit));
    return vec2<f32>(near, select(0.0, 1.0, near <= far));
}

// `reflections::Ray::nearest`: the first triangle past `(after_t,
// after_face)` where `after`, equal distances by number.
fn scene_nearest(origin: vec3<f32>, way: vec3<f32>, after: bool, after_t: f32, after_face: u32) -> SceneMet {
    let size = abs(way);
    var kz = select(0u, 1u, size.y > size.x);
    if (size.z > size[kz]) {
        kz = 2u;
    }
    var kx = (kz + 1u) % 3u;
    var ky = (kz + 2u) % 3u;
    if (way[kz] < 0.0) {
        let swap = kx;
        kx = ky;
        ky = swap;
    }
    let shear = vec3<f32>(way[kx] / way[kz], way[ky] / way[kz], 1.0 / way[kz]);
    let inverse_way = select(vec3<f32>(1e20, 1e20, 1e20), 1.0 / way, size > vec3<f32>(1e-20, 1e-20, 1e-20));
    var best = SceneMet(false, 3.4e38, 0u, 0u, vec3<f32>(0.0, 0.0, 0.0), false);
    // The boxes met and not walked yet, and where each is met. Of two the nearer
    // is walked first, so that what it holds hides the other.
    var stack: array<u32, 32>;
    var from_t: array<f32, 32>;
    var top = select(1u, 0u, scene_tree() == scene_leaves());
    stack[0] = 0u;
    from_t[0] = 0.0;
    while (top > 0u) {
        top -= 1u;
        if (from_t[top] > best.t) {
            continue;
        }
        let b = scene_tree() + stack[top] * SCENE_BOX;
        let first = src0[b + 3u];
        let count = src0[b + 7u];
        if (count == 0u) {
            let one = scene_enters(first, origin, inverse_way, best.t);
            let two = scene_enters(first + 1u, origin, inverse_way, best.t);
            let swapped = one.x < two.x;
            let far = select(one, two, swapped);
            let near = select(two, one, swapped);
            let last = select(first, first + 1u, swapped);
            if (far.y == 1.0) {
                stack[top] = last;
                from_t[top] = far.x;
                top += 1u;
            }
            if (near.y == 1.0) {
                stack[top] = 2u * first + 1u - last;
                from_t[top] = near.x;
                top += 1u;
            }
            continue;
        }
        for (var k = first; k < first + count; k++) {
            let record = scene_leaves() + k * SCENE_FACE;
            var s: array<vec2<f32>, 3>;
            var along: vec3<f32>;
            for (var c = 0u; c < 3u; c++) {
                let at = record + 3u + 3u * c;
                let p = vec3<f32>(scene_m(at), scene_m(at + 1u), scene_m(at + 2u)) - origin;
                s[c] = vec2<f32>(p[kx] - shear.x * p[kz], p[ky] - shear.y * p[kz]);
                along[c] = p[kz];
            }
            // Each corner's opposite edge.
            var v: vec3<f32>;
            for (var c = 0u; c < 3u; c++) {
                let i = (c + 1u) % 3u;
                let j = (c + 2u) % 3u;
                v[c] = s[j].x * s[i].y - s[j].y * s[i].x;
            }
            let det = v.x + v.y + v.z;
            if (det == 0.0) {
                continue;
            }
            let side = sign(det);
            var inside = true;
            for (var c = 0u; c < 3u; c++) {
                let edge = side * (s[(c + 2u) % 3u] - s[(c + 1u) % 3u]);
                let owns = edge.y < 0.0 || (edge.y == 0.0 && edge.x > 0.0);
                inside = inside && (v[c] * side > 0.0 || (v[c] == 0.0 && owns));
            }
            if (!inside) {
                continue;
            }
            let w = v / det;
            let t = shear.z * dot(w, along);
            let face = src0[record + 1u];
            let back = det < 0.0;
            if (!(t > 0.0) || (back && src0[record + 2u] == 1u)) {
                continue;
            }
            if (after && (t < after_t || (t == after_t && face <= after_face))) {
                continue;
            }
            if (best.found && (best.t < t || (best.t == t && best.face < face))) {
                continue;
            }
            best = SceneMet(true, t, face, record, w, back);
        }
    }
    return best;
}

// Environment `e`'s panorama itself toward the world way `d`.
fn scene_sharp(e: u32, d: vec3<f32>) -> vec3<f32> {
    return scene_map(e, 0u, scene_turn(e, d));
}

// `TileCx::along`: what a ray sees.
fn scene_along(origin: vec3<f32>, way: vec3<f32>) -> vec3<f32> {
    var sum = vec3<f32>(0.0, 0.0, 0.0);
    var through = 1.0;
    var met = SceneMet(false, 0.0, 0u, 0u, vec3<f32>(0.0, 0.0, 0.0), false);
    while (through > 0.0) {
        met = scene_nearest(origin, way, met.found, met.t, met.face);
        if (!met.found) {
            for (var k = 0u; k < scene_environments(); k++) {
                sum += through * scene_sharp(scene_around() + k * SCENE_AROUND, way);
            }
            break;
        }
        // A leaf's corners lie 5 words before where a view's record has
        // them; its normals and texture points follow them.
        let h = Hit(met.record - 5u, src0[met.record], vec3<f32>(0.0), vec3<f32>(0.0), met.w, 1.0, met.t, met.back, true, met.record + 12u, false);
        let mode = src0[h.mat + 4u];
        let c = scene_colour(h);
        if (mode == 1u && c.w < scene_m(h.mat + 5u)) {
            continue;
        }
        var light = c.xyz;
        if (src0[h.mat + 6u] != 0u) {
            light = scene_shade(scene_surface(h, c.xyz, -way, false), false, vec3<f32>(0.0, 0.0, 0.0));
        }
        let cover = select(1.0, c.w, mode == 2u);
        sum += through * cover * light;
        through *= 1.0 - cover;
    }
    return sum;
}

// `reflections::mirrored`: the light the surface mirrors.
fn scene_mirrored(s: SceneSurface) -> vec3<f32> {
    let a2 = s.roughness * s.roughness * s.roughness * s.roughness;
    let count = select(scene_samples(), 1u, a2 == 0.0);
    let off = scene_unit(2.0 * max(dot(s.n, s.v), 1e-4) * s.n - s.v);
    let helper = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), abs(off.z) < 0.999);
    let right = scene_unit(cross(helper, off));
    let up = cross(off, right);
    let start = s.at + s.n * scene_mirror_bias();
    var sum = vec3<f32>(0.0, 0.0, 0.0);
    var whole = 0.0;
    for (var i = 0u; i < count; i++) {
        let u = (f32(i) + 0.5) / f32(count);
        let denom = (1.0 - u) + a2 * u;
        let along = sqrt((1.0 - u) / denom);
        let spread = sqrt(a2 * u / denom);
        // The golden angle, as turns: kept inside one.
        let turn = 2.0 * SCENE_PI * fract(f32(i) * 0.3819660112501051);
        let mid = (right * cos(turn) + up * sin(turn)) * spread + off * along;
        let way = 2.0 * along * mid - off;
        let weight = dot(off, way);
        if (weight <= 0.0 || dot(s.n, way) <= 0.0) {
            continue;
        }
        sum += weight * scene_along(start, way);
        whole += weight;
    }
    return select(sum, sum / whole, whole > 0.0);
}

// A hit again at `at`, by the code that found it: the card's record `e` for
// the tile whose corner is `q`, or list entry `e`.
fn scene_again(e: u32, card: bool, q: vec2<f32>, at: vec2<f32>) -> Hit {
    var g: SceneEdges;
    var r = e;
    if (card) {
        g = scene_card_edges(r, q);
    } else {
        g = scene_edges(e);
        r = scene_record(src1[scene_entries() + SCENE_ENTRY * e]);
    }
    return scene_hit(r, g, scene_values(g, at));
}

fn scene_fragment(h: Hit) -> vec4<f32> {
    let c = scene_colour(h);
    if (src0[h.mat + 6u] == 0u) {
        return c;
    }
    let s = scene_surface(h, c.xyz, scene_to_eye(), scene_perspective() == 1u);
    let traced = scene_samples() > 0u && s.roughness <= scene_max_roughness();
    var seen = vec3<f32>(0.0, 0.0, 0.0);
    if (WHOLE && traced) {
        seen = scene_mirrored(s);
    }
    return vec4<f32>(scene_shade(s, traced, seen), c.w);
}

// `TileCx::behind`: the shown panoramas at `q`, the offset in the output's
// rectangle, alpha 1; nothing where none is shown.
fn scene_behind(q: vec2<f32>) -> vec4<f32> {
    let r = scene_rays();
    let way = scene_v3(r) + q.x * scene_v3(r + 3u) + q.y * scene_v3(r + 6u);
    var back = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    for (var k = 0u; k < scene_environments(); k++) {
        let e = scene_around() + k * SCENE_AROUND;
        if (src0[e + 42u] == 1u) {
            back = vec4<f32>(back.xyz + scene_sharp(e, way), 1.0);
        }
    }
    return back;
}

// How far from 1 an opaque texel's sampled alpha may round: eight steps.
const OPAQUE_ROUNDING: f32 = 4.8e-7;

// What the last dispatch of a view's colour does with a pixel's sum, which
// would else be another pass: straight colour times the exposure and the
// brightest value it reaches (`scene_resolve.wgsl`), then, where
// `scene_finish()` is 2, `source_over` of it in Normal at `scene_cover()` on
// the opaque colour `scene_under()`.
fn scene_write(i: u32, sum: vec4<f32>) {
    if (scene_finish() == 0u) {
        put_rgb(i, sum.xyz);
        put_alpha(i, sum.w);
        return;
    }
    // `resize::UNPREMULTIPLY_FLOOR`: 1 / 65535.
    var c = select(vec3<f32>(0.0, 0.0, 0.0), sum.xyz / sum.w, sum.w >= 1.5259022e-5);
    c *= scene_gain();
    atomicMax(&flags[0], bitcast<u32>(max(max(c.x, max(c.y, c.z)), 0.0)));
    var a = clamp(sum.w, 0.0, 1.0);
    if (scene_finish() == 2u) {
        let s = a * scene_cover();
        let under = scene_under();
        if (s <= 0.0) {
            c = under;
            a = 1.0;
        } else if (s == 1.0) {
            a = 1.0;
        } else {
            // `over.wgsl`'s sum with an opaque under, in its order.
            let ab = opaque(1.0);
            let b = vec3<f32>(opaque(c.x), opaque(c.y), opaque(c.z));
            a = s + ab * (1.0 - s);
            c = (s * (1.0 - ab) * c + s * ab * b + (1.0 - s) * ab * under) / a;
        }
    }
    put_rgb(i, c);
    put_alpha(i, a);
}

// Thread `t`'s pixel, from the rectangle's corner: the dispatch takes the tiles
// from (`scene_left()`, `scene_top()`), `scene_span()` a row, and a tile's 256
// threads take its
// pixels in blocks of 8 by 4, so the threads a device runs as one see the same
// few triangles.
fn scene_pixel(t: u32) -> vec2<u32> {
    let tile = t / (SCENE_TILE * SCENE_TILE);
    let k = t % (SCENE_TILE * SCENE_TILE);
    let inner = vec2<u32>((k & 7u) | ((k >> 2u) & 8u), ((k >> 3u) & 3u) | ((k >> 4u) & 12u));
    return vec2<u32>(scene_left() + tile % scene_span(), scene_top() + tile / scene_span()) * SCENE_TILE + inner;
}

fn body(t: u32, _x: i32, _y: i32) {
    let on = out_desc();
    let px = scene_pixel(t);
    let size = select(vec2<u32>(on.w, on.h), vec2<u32>(scene_size(), scene_size()), scene_mode() == 3u);
    if (any(px >= size)) {
        return;
    }
    let i = px.y * size.x + px.x;
    let tile = px / SCENE_TILE;
    let inner = px - tile * SCENE_TILE;
    let corner = vec2<f32>(inner);
    // A tile's solid entries, then its blended ones.
    let list = scene_lists() + 2u * (tile.y * scene_across() + tile.x);
    let first = src1[list];
    let blended = src1[list + 1u];
    let last = src1[list + 2u];

    // Of a depth's one sample where the tile lists no solid triangle, the
    // card's mark says all: nothing, or the one triangle whose edges, weights
    // and three depths give the depth as `scene_hit` does.
    if (DEPTH_ONLY && first == blended) {
        var seen = scene_empty();
        if (scene_card() > 0u) {
            let mark = bitcast<u32>(tmp[scene_ids() + px.y * scene_stride() + px.x]);
            if (mark != 0u) {
                let r = scene_records() + (mark - SCENE_ID) * SCENE_CARD_RECORD;
                let g = scene_card_edges(r, vec2<f32>(tile * SCENE_TILE));
                let v = scene_values(g, corner + scene_tap(0u));
                seen = dot(scene_weights(r, v).xyz, scene_v3(r + 5u));
            }
        }
        scene_deep(i, seen);
        return;
    }
    let n = on.w * on.h;
    // The samples are added in order to what the views before left.
    var sum = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    if (scene_mode() == 0u) {
        sum = vec4<f32>(dst[3u * i], dst[3u * i + 1u], dst[3u * i + 2u], dst[3u * n + i]);
    }
    // A pixel of a tile no triangle is listed in, that the card left clear and
    // nothing lies behind, has no sample to walk.
    if (scene_mode() == 2u && first == last && scene_environments() == 0u) {
        var met = false;
        for (var s = 0u; s < scene_taps() && scene_card() > 0u; s++) {
            let plane = scene_ids() + s * scene_stride() * on.h;
            met = met || bitcast<u32>(tmp[plane + px.y * scene_stride() + px.x]) != 0u;
        }
        if (!met) {
            scene_write(i, sum);
            return;
        }
    }
    // Four samples at a time, so what is kept of each stays in registers.
    for (var four = 0u; four < scene_taps(); four += 4u) {
        let taps = min(scene_taps() - four, 4u);
        // Each sample's nearest solid fragment: whether it has one, its depth,
        // its number among the scene's triangles, and where it is found again:
        // a list entry, or the record of one of the card's.
        var found = vec4<bool>(false, false, false, false);
        var carded = vec4<bool>(false, false, false, false);
        var nearest: vec4<u32>;
        var numbers: vec4<u32>;
        var depth: vec4<f32>;
        var v: vec3<f32>;
        if (scene_card() > 0u) {
            for (var s = 0u; s < taps; s++) {
                let plane = scene_ids() + (four + s) * scene_stride() * on.h;
                let mark = bitcast<u32>(tmp[plane + px.y * scene_stride() + px.x]);
                if (mark == 0u) {
                    continue;
                }
                // The pass has tested the sample: the nearest of the card's.
                let r = scene_records() + (mark - SCENE_ID) * SCENE_CARD_RECORD;
                // Asked only by what the lists hold here, and by a map,
                // whose value it is: worked out from the triangle found, as a
                // list's is. A tile that lists nothing, the usual one where
                // the card draws, reads the marks and shades, no more.
                if (first < last || scene_mode() == 3u) {
                    let g = scene_card_edges(r, vec2<f32>(tile * SCENE_TILE));
                    depth[s] = scene_hit(r, g, scene_values(g, corner + scene_tap(four + s))).depth;
                    numbers[s] = src1[r + 18u];
                }
                nearest[s] = r;
                found[s] = true;
                carded[s] = true;
            }
        }
        for (var e = first; e < blended; e++) {
            if (!scene_boxed(e, inner)) {
                continue;
            }
            let g = scene_edges(e);
            let r = scene_record(src1[scene_entries() + SCENE_ENTRY * e]);
            for (var s = 0u; s < taps; s++) {
                if (!scene_covers(g, corner + scene_tap(four + s), &v)) {
                    continue;
                }
                let h = scene_hit(r, g, v);
                let number = src1[r + 18u];
                if (!scene_nearer(h.depth, number, found[s], depth[s], numbers[s])) {
                    continue;
                }
                if (src0[h.mat + 4u] == 1u && scene_colour(h).w < scene_m(h.mat + 5u)) {
                    continue;
                }
                depth[s] = h.depth;
                numbers[s] = number;
                nearest[s] = e;
                found[s] = true;
                carded[s] = false;
            }
        }
        // A depth is of one sample.
        if (DEPTH_ONLY || scene_mode() == 1u || scene_mode() == 3u) {
            scene_deep(i, select(scene_empty(), depth.x, found.x));
            return;
        }
        // With `ShadeOnce`, the solid fragment each sample's triangle was
        // shaded as, by the first of them to reach it; without see-through
        // surfaces nothing is kept, and the samples that fragment was added
        // for are `done`.
        var shades: array<vec4<f32>, 4>;
        var shaded = vec4<bool>(false, false, false, false);
        var done = vec4<bool>(false, false, false, false);
        for (var s = 0u; s < taps; s++) {
            if (FAST && done[s]) {
                continue;
            }
            let d = corner + scene_tap(four + s);
            let solid = found[s];
            var c = vec4<f32>(0.0, 0.0, 0.0, 0.0);
            // How many samples `c` is the colour of.
            var times = 1.0;
            if (BLENDED) {
                // From the front back, so that nothing behind what hides it is
                // shaded: nearer first, of equal depths the later entry (lists are
                // in scene order, which the CPU lays from the back). A walk of
                // the blended list keeps the foremost eight that cover the
                // sample, sorted, in two vectors, so they stay in registers; where
                // there are more, they are laid and the list is walked again for
                // what lies behind the last. The nearest solid comes after them.
                let limit = depth[s];
                var through = 1.0;
                var laid_depth = 0.0;
                // The entry last laid: past them all before any is.
                var laid = last;
                var more = true;
                while (more && through > 0.0) {
                    var near_e = vec4<u32>(SCENE_NONE);
                    var far_e = vec4<u32>(SCENE_NONE);
                    var near_d = vec4<f32>(0.0);
                    var far_d = vec4<f32>(0.0);
                    more = false;
                    for (var e = blended; e < last; e++) {
                        if (!scene_boxed(e, inner)) {
                            continue;
                        }
                        let g = scene_edges(e);
                        if (!scene_covers(g, d, &v)) {
                            continue;
                        }
                        let at = scene_hit(scene_record(src1[scene_entries() + SCENE_ENTRY * e]), g, v).depth;
                        if (solid && at >= limit) {
                            continue;
                        }
                        if (!(laid == last || at > laid_depth || (at == laid_depth && e < laid))) {
                            continue;
                        }
                        // Its place is before all as far as it, which are earlier
                        // entries; each of those moves one on, the last of eight
                        // out.
                        let a = (near_e == vec4<u32>(SCENE_NONE)) | (near_d >= vec4<f32>(at));
                        let b = (far_e == vec4<u32>(SCENE_NONE)) | (far_d >= vec4<f32>(at));
                        more = more || far_e.w != SCENE_NONE;
                        let after_a = vec4<bool>(false, a.xyz);
                        let after_b = vec4<bool>(a.w, b.xyz);
                        let next_e = vec4<u32>(near_e.w, far_e.xyz);
                        let next_d = vec4<f32>(near_d.w, far_d.xyz);
                        far_e = select(far_e, select(vec4<u32>(e), next_e, after_b), b);
                        far_d = select(far_d, select(vec4<f32>(at), next_d, after_b), b);
                        near_e = select(near_e, select(vec4<u32>(e), vec4<u32>(e, near_e.xyz), after_a), a);
                        near_d = select(near_d, select(vec4<f32>(at), vec4<f32>(at, near_d.xyz), after_a), a);
                    }
                    // Each in turn from the front of the eight, then the solid.
                    var under = solid && !more;
                    while (through > 0.0 && (near_e.x != SCENE_NONE || under)) {
                        let e = near_e.x;
                        let behind = e == SCENE_NONE;
                        // The hit again, by the code that found it; with
                        // `ShadeOnce` a solid one is the triangle's, shaded at
                        // the middle of the samples that see it, which is inside
                        // it.
                        var f: vec4<f32>;
                        var at = d;
                        var as_one = 4u;
                        if (FAST && behind && (scene_fast() & 1u) != 0u) {
                            var middle = vec2<f32>(0.0, 0.0);
                            var seeing = 0.0;
                            for (var t = 0u; t < taps; t++) {
                                if (found[t] && carded[t] == carded[s] && nearest[t] == nearest[s]) {
                                    middle += scene_tap(four + t);
                                    seeing += 1.0;
                                    if (shaded[t]) {
                                        as_one = t;
                                    }
                                }
                            }
                            at = corner + middle / seeing;
                        }
                        if (as_one < 4u) {
                            f = shades[as_one];
                        } else {
                            let again = select(e, nearest[s], behind);
                            f = scene_fragment(scene_again(again, behind && carded[s], vec2<f32>(tile * SCENE_TILE), at));
                            if (FAST && behind && (scene_fast() & 1u) != 0u) {
                                shades[s] = f;
                                shaded[s] = true;
                            }
                        }
                        let alpha = select(f.w, 1.0, behind);
                        c += through * vec4<f32>(f.xyz * alpha, alpha);
                        // An opaque picture's alpha is a sum of weights, a few
                        // roundings off 1.
                        through = select(through * (1.0 - alpha), 0.0, 1.0 - alpha < OPAQUE_ROUNDING);
                        if (behind) {
                            under = false;
                        } else {
                            laid_depth = near_d.x;
                            laid = e;
                        }
                        near_e = vec4<u32>(near_e.yzw, far_e.x);
                        near_d = vec4<f32>(near_d.yzw, far_d.x);
                        far_e = vec4<u32>(far_e.yzw, SCENE_NONE);
                        far_d = vec4<f32>(far_d.yzw, 0.0);
                    }
                }
                if (EFFECTS && !solid && through > 0.0) {
                    c += through * scene_behind(vec2<f32>(px) + scene_tap(four + s));
                }
            } else if (solid) {
                var at = d;
                if (FAST && (scene_fast() & 1u) != 0u) {
                    // Those of the four that see this sample's triangle,
                    // shaded at their middle, which is inside it.
                    let same = found & (carded == vec4<bool>(carded[s])) & (nearest == vec4<u32>(nearest[s]));
                    var middle = vec2<f32>(0.0, 0.0);
                    times = 0.0;
                    for (var t = 0u; t < taps; t++) {
                        if (same[t]) {
                            middle += scene_tap(four + t);
                            times += 1.0;
                        }
                    }
                    at = corner + middle / times;
                    done = done | same;
                }
                c += vec4<f32>(scene_fragment(scene_again(nearest[s], carded[s], vec2<f32>(tile * SCENE_TILE), at)).xyz, 1.0);
            } else if (EFFECTS) {
                c += scene_behind(vec2<f32>(px) + scene_tap(four + s));
            }
            let share = c * scene_weight() * times;
            if (scene_mode() == 2u && four + s == 0u) {
                sum = share;
            } else {
                sum += share;
            }
        }
    }
    if (!DEPTH_ONLY) {
        scene_write(i, sum);
    }
}

// What a depth's sample keeps: a map's texel in the scratch, or the output's.
fn scene_deep(i: u32, seen: f32) {
    if (scene_mode() == 3u) {
        tmp[scene_first() + i] = seen;
    } else {
        dst[i] = seen;
    }
}

// Sample `s`'s place in its pixel.
fn scene_tap(s: u32) -> vec2<f32> {
    return vec2<f32>(scene_offsets(2u * s), scene_offsets(2u * s + 1u));
}
