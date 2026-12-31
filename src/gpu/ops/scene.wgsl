// `raster::TileCx::tile` for one coverage sample of each pixel, transcribed.
// A triangle's edges are planes over the pixel's offset inside its 16-pixel
// tile, their constants made for the tile in f64, so an f32 edge near a
// sample is told from it as f64 tells it. The nearest `Opaque` or `Mask`
// fragment is found first; the `Blend` ones in front of it are then taken
// farthest first (equal depths in scene order), each found by a pass over the
// tile's list, so no fragment is stored. A shadow map is drawn the same way,
// its depths kept in `tmp`, map after map.

const SCENE_TILE: u32 = 16u;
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
const SCENE_AROUND: u32 = 42u;
const SCENE_LIGHT: u32 = 16u;
const SCENE_TRIANGLE: u32 = 44u;
const SCENE_PI: f32 = 3.14159265358979;

fn scene_m(i: u32) -> f32 {
    return bitcast<f32>(src0[i]);
}

fn scene_v(i: u32) -> f32 {
    return bitcast<f32>(src1[i]);
}

fn scene_v3(i: u32) -> vec3<f32> {
    return vec3<f32>(scene_v(i), scene_v(i + 1u), scene_v(i + 2u));
}

struct Hit {
    tri: u32, // its record's first word
    mat: u32, // its material's
    covered: bool,
    w: vec3<f32>, // perspective-correct
    sum: f32,
    depth: f32,
}

// The triangle of list entry `e` at `d`, the sample's offset in its tile.
fn scene_hit(e: u32, d: vec2<f32>) -> Hit {
    let t = scene_lights() * SCENE_LIGHT + src1[e] * SCENE_TRIANGLE;
    let owns = src1[t + 1u];
    var v = vec3<f32>(0.0, 0.0, 0.0);
    var covered = true;
    for (var k = 0u; k < 3u; k++) {
        v[k] = scene_v(t + 2u + 2u * k) * d.x + scene_v(t + 3u + 2u * k) * d.y + scene_v(e + 1u + k);
        covered = covered && (v[k] > 0.0 || (v[k] == 0.0 && ((owns >> k) & 1u) == 1u));
    }
    let w = v * scene_v3(t + 8u);
    let sum = w.x + w.y + w.z;
    let at = w / sum;
    return Hit(t, src1[t], covered, at, sum, dot(at, scene_v3(t + 11u)));
}

fn scene_texel(m: u32, x: i32, y: i32, c: u32) -> f32 {
    let w = src0[m + 1u];
    return scene_m(src0[m] + (u32(y) * w + u32(x)) * src0[m + 3u] + c);
}

// `warp::PointSampler` on the texture whose words are at `m`: straight
// colour, alpha.
fn scene_sample(m: u32, at: vec2<f32>, scale: vec2<f32>) -> vec4<f32> {
    let hi = vec2<i32>(i32(src0[m + 1u]) - 1, i32(src0[m + 2u]) - 1);
    let stride = src0[m + 3u];
    let has_alpha = src0[m + 4u] == 1u;
    let ch = select(stride, stride - 1u, has_alpha);
    let kernel = src0[m + 5u];
    var c = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    if (kernel == 0u) {
        let x = clamp(i32(floor(at.x)), 0, hi.x);
        let y = clamp(i32(floor(at.y)), 0, hi.y);
        for (var k = 0u; k < ch; k++) {
            c[k] = scene_texel(m, x, y, k);
        }
        if (has_alpha) {
            c.w = scene_texel(m, x, y, ch);
            if (c.w > GATHER_EPSILON) {
                c = vec4<f32>(c.xyz / c.w, c.w);
            }
        }
    } else {
        var wx: array<f32, 48>;
        var wy: array<f32, 48>;
        let ax = gather_axis(kernel, at.x - 0.5, scale.x, &wx);
        let ay = gather_axis(kernel, at.y - 0.5, scale.y, &wy);
        var sum = vec4<f32>(0.0, 0.0, 0.0, 0.0);
        for (var j = 0; j < ay.n; j++) {
            let y = clamp(ay.first + j, 0, hi.y);
            var line = vec4<f32>(0.0, 0.0, 0.0, 0.0);
            for (var i = 0; i < ax.n; i++) {
                let x = clamp(ax.first + i, 0, hi.x);
                var v = vec4<f32>(0.0, 0.0, 0.0, 0.0);
                for (var k = 0u; k < ch; k++) {
                    v[k] = scene_texel(m, x, y, k);
                }
                if (has_alpha) {
                    v.w = scene_texel(m, x, y, ch);
                }
                line += wx[i] * v;
            }
            sum += wy[j] * line;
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

// Corner `k` of triangle `t` in the set the texture at `m` reads, scaled and
// turned into its texels but not yet moved.
fn scene_turned(t: u32, m: u32, k: u32) -> vec2<f32> {
    let at = t + 32u + 4u * k + 2u * src0[m + 14u];
    let p = vec2<f32>(scene_v(at), scene_v(at + 1u));
    return vec2<f32>(
        scene_m(m + 8u) * p.x + scene_m(m + 9u) * p.y,
        scene_m(m + 11u) * p.x + scene_m(m + 12u) * p.y,
    );
}

// That corner where it is read (`raster::coordinates`, in texels).
fn scene_corner(t: u32, m: u32, k: u32) -> vec2<f32> {
    return scene_turned(t, m, k) + vec2<f32>(scene_m(m + 10u), scene_m(m + 13u));
}

// The texture whose words are `place` past its material's at a fragment
// (`raster::texture_at`); white where there is none.
fn scene_texture(h: Hit, place: u32) -> vec4<f32> {
    let m = h.mat + place;
    if (src0[m + 1u] == 0u) {
        return vec4<f32>(1.0, 1.0, 1.0, 1.0);
    }
    let t = h.tri;
    let size = vec2<f32>(f32(src0[m + 1u]), f32(src0[m + 2u]));
    let a = scene_corner(t, m, 0u);
    let b = scene_corner(t, m, 1u);
    let c = scene_corner(t, m, 2u);
    let u = vec3<f32>(a.x, b.x, c.x);
    let v = vec3<f32>(a.y, b.y, c.y);
    let iw = scene_v3(t + 8u);
    // The weights a pixel right and a pixel down, less these: worked out as
    // the change itself.
    let px = vec3<f32>(scene_v(t + 2u), scene_v(t + 4u), scene_v(t + 6u)) * iw;
    let py = vec3<f32>(scene_v(t + 3u), scene_v(t + 5u), scene_v(t + 7u)) * iw;
    let sx = px.x + px.y + px.z;
    let sy = py.x + py.y + py.z;
    let wx = (px - h.w * sx) / (h.sum + sx);
    let wy = (py - h.w * sy) / (h.sum + sy);
    var scale = vec2<f32>(length(vec2<f32>(dot(wx, u), dot(wy, u))), length(vec2<f32>(dot(wx, v), dot(wy, v))));
    // Not finite is 1, as the CPU's.
    scale = select(vec2<f32>(1.0, 1.0), scale, scale < vec2<f32>(3.4e38, 3.4e38));
    let at = vec2<f32>(
        scene_wrap(dot(h.w, u), size.x, src0[m + 6u]),
        scene_wrap(dot(h.w, v), size.y, src0[m + 7u]),
    );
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
fn scene_bent(t: u32, m: u32, n: vec3<f32>, map: vec3<f32>, scale: f32) -> vec3<f32> {
    let e1 = scene_v3(t + 17u) - scene_v3(t + 14u);
    let e2 = scene_v3(t + 20u) - scene_v3(t + 14u);
    let first = scene_turned(t, m, 0u);
    let d1 = scene_turned(t, m, 1u) - first;
    let d2 = scene_turned(t, m, 2u) - first;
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
    if (scene_shadows() == 0u) {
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

// `environment::Environment::light` of environment `e` on a surface: what it
// sends back of the light all round.
fn scene_around_light(e: u32, n: vec3<f32>, v: vec3<f32>, n_v: f32, roughness: f32, diffuse: vec3<f32>, f0: vec3<f32>) -> vec3<f32> {
    let rx = vec3<f32>(scene_m(e), scene_m(e + 1u), scene_m(e + 2u));
    let ry = vec3<f32>(scene_m(e + 3u), scene_m(e + 4u), scene_m(e + 5u));
    let rz = vec3<f32>(scene_m(e + 6u), scene_m(e + 7u), scene_m(e + 8u));
    let d = scene_unit(vec3<f32>(dot(rx, n), dot(ry, n), dot(rz, n)));
    let off = 2.0 * n_v * n - v;
    let mirror = scene_unit(vec3<f32>(dot(rx, off), dot(ry, off), dot(rz, off)));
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
    // The maps stand at a fifth of roughness each, the sharp one at 0.
    let place = roughness * 5.0;
    let k = min(u32(place), 5u);
    var back = scene_map(e, k, mirror);
    if (k < 5u) {
        back += (scene_map(e, k + 1u, mirror) - back) * (place - f32(k));
    }
    let r = vec4<f32>(1.0 - roughness, 0.0425 - 0.0275 * roughness, 1.04 - 0.572 * roughness, 0.022 * roughness - 0.04);
    let glance = min(r.x * r.x, exp2(-9.28 * n_v)) * r.x + r.y;
    return diffuse * soft + (f0 * (r.z - 1.04 * glance) + r.w + 1.04 * glance) * back;
}

// `shade::shade`, every point relative to the eye (or the camera).
fn scene_shade(h: Hit, base: vec3<f32>) -> vec3<f32> {
    let t = h.tri;
    let m = h.mat;
    let at = h.w.x * scene_v3(t + 14u) + h.w.y * scene_v3(t + 17u) + h.w.z * scene_v3(t + 20u);
    var n = scene_unit(h.w.x * scene_v3(t + 23u) + h.w.y * scene_v3(t + 26u) + h.w.z * scene_v3(t + 29u));
    if (src0[m + SCENE_NORMAL + 1u] != 0u) {
        n = scene_bent(t, m + SCENE_NORMAL, n, scene_texture(h, SCENE_NORMAL).xyz, scene_m(m + SCENE_BEND));
    }
    if (((src1[t + 1u] >> 3u) & 1u) == 1u) {
        n = -n;
    }
    let v = select(scene_to_eye(), scene_unit(-at), scene_perspective() == 1u);
    let steer = scene_texture(h, SCENE_STEER);
    let metallic = clamp(scene_m(m + 7u) * steer.z, 0.0, 1.0);
    let roughness = clamp(scene_m(m + 8u) * steer.y, 0.0, 1.0);
    let open = 1.0 + scene_m(m + SCENE_DARKEN) * (clamp(scene_texture(h, SCENE_OPEN).x, 0.0, 1.0) - 1.0);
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
        e *= scene_open(k, at, n);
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
    let glow = scene_texture(h, SCENE_GLOW).xyz;
    out = out / 203.0 + vec3<f32>(scene_m(m + 9u), scene_m(m + 10u), scene_m(m + 11u)) * glow;
    for (var k = 0u; k < scene_environments(); k++) {
        let e = scene_around() + k * SCENE_AROUND;
        out += scene_around_light(e, n, v, n_v, roughness, diffuse, f0) * open;
    }
    return out;
}

fn scene_fragment(h: Hit) -> vec4<f32> {
    let c = scene_colour(h);
    if (src0[h.mat + 6u] == 0u) {
        return c;
    }
    return vec4<f32>(scene_shade(h, c.xyz), c.w);
}

fn body(i: u32, x: i32, y: i32) {
    let on = out_desc();
    var px = vec2<u32>(u32(x - on.x), u32(y - on.y));
    if (scene_mode() == 3u) {
        px = vec2<u32>(i % scene_size(), i / scene_size());
    }
    let tile = px / SCENE_TILE;
    let d = vec2<f32>(px - tile * SCENE_TILE) + scene_offset();
    let list = scene_lists() + tile.y * scene_across() + tile.x;
    let first = scene_entries() + 4u * src1[list];
    let last = scene_entries() + 4u * src1[list + 1u];

    var found = false;
    var nearest: Hit;
    for (var e = first; e < last; e += 4u) {
        let h = scene_hit(e, d);
        let mode = src0[h.mat + 4u];
        if (!h.covered || mode == 2u || (found && h.depth >= nearest.depth)) {
            continue;
        }
        if (mode == 1u && scene_colour(h).w < scene_m(h.mat + 5u)) {
            continue;
        }
        nearest = h;
        found = true;
    }
    if (scene_mode() == 1u || scene_mode() == 3u) {
        let depth = select(scene_empty(), nearest.depth, found);
        if (scene_mode() == 3u) {
            tmp[scene_first() + i] = depth;
        } else {
            dst[i] = depth;
        }
        return;
    }
    var c = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    if (found) {
        c = vec4<f32>(scene_fragment(nearest).xyz, 1.0);
    }
    // Lists are in scene order, so of equal depths the first entry not yet
    // laid is next.
    var laid_depth = 0.0;
    var laid = 0u;
    loop {
        var some = false;
        var next: Hit;
        var next_entry = 0u;
        for (var e = first; e < last; e += 4u) {
            let h = scene_hit(e, d);
            if (!h.covered || src0[h.mat + 4u] != 2u || (found && h.depth >= nearest.depth)) {
                continue;
            }
            let waits = laid == 0u || h.depth < laid_depth || (h.depth == laid_depth && e > laid);
            if (waits && (!some || h.depth > next.depth)) {
                next = h;
                next_entry = e;
                some = true;
            }
        }
        if (!some) {
            break;
        }
        let f = scene_fragment(next);
        c = vec4<f32>(f.xyz * f.w, f.w) + c * (1.0 - f.w);
        laid_depth = next.depth;
        laid = next_entry;
    }
    let share = c * scene_weight();
    let n = on.w * on.h;
    if (scene_mode() == 2u) {
        put_rgb(i, share.xyz);
        put_alpha(i, share.w);
    } else {
        put_rgb(i, vec3<f32>(dst[3u * i], dst[3u * i + 1u], dst[3u * i + 2u]) + share.xyz);
        put_alpha(i, dst[3u * n + i] + share.w);
    }
}
