
// `demosaic::ahd`'s interpolation (Hirakawa and Parks, ported from
// LightCraft, MIT), over a window `bw` x `bh` of the area at (x0, y0),
// which may reach past its edges: src0 the mosaic, mirrored there. The
// window's planes stand in the scratch: the two greens, the two candidates
// (three each), their CIELAB (three each), their homogeneity. `pass` 0
// makes the greens, 1 the candidates and their CIELAB, 2 the homogeneity,
// 3 keeps the more homogeneous (dst, inside the window's margin). Each pass
// is right one photosite further in than the last.
const MARGIN: i32 = 3;
const RGB: u32 = 2u;
const LAB: u32 = 8u;
const EVEN: u32 = 14u;

// `reflect`: -k is k, n - 1 + k is n - 1 - k.
fn mirror(i: i32, n: i32) -> i32 {
    if (i >= 0 && i < n) {
        return i;
    }
    if (n == 1) {
        return 0;
    }
    let period = 2 * (n - 1);
    let k = ((i % period) + period) % period;
    return select(k, period - k, k >= n);
}

fn row_of(y: i32) -> i32 {
    return mirror(raw_ahd_y0() + y, i32(mosaic_h()));
}

fn col_of(x: i32) -> i32 {
    return mirror(raw_ahd_x0() + x, i32(mosaic_w()));
}

fn mos(x: i32, y: i32) -> f32 {
    return photosite(row_of(y), col_of(x));
}

fn filter_at(x: i32, y: i32) -> u32 {
    return colour(row_of(y), col_of(x));
}

// A window position's element, held to the window.
fn at(x: i32, y: i32) -> u32 {
    let w = i32(raw_ahd_bw());
    let h = i32(raw_ahd_bh());
    return u32(clamp(y, 0, h - 1) * w + clamp(x, 0, w - 1));
}

fn plane(k: u32) -> u32 {
    return k * raw_ahd_bw() * raw_ahd_bh();
}

fn triple(base: u32, i: u32) -> vec3<f32> {
    let o = plane(base) + 3u * i;
    return vec3<f32>(tmp[o], tmp[o + 1u], tmp[o + 2u]);
}

fn put_triple(base: u32, i: u32, v: vec3<f32>) {
    let o = plane(base) + 3u * i;
    tmp[o] = v.x;
    tmp[o + 1u] = v.y;
    tmp[o + 2u] = v.z;
}

fn estimate(c: f32, near0: f32, near1: f32, far0: f32, far1: f32) -> f32 {
    let est = (near0 + near1) * 0.5 + (2.0 * c - far0 - far1) * 0.25;
    return clamp(est, min(near0, near1), max(near0, near1));
}

fn greens(i: u32, x: i32, y: i32) {
    let c = mos(x, y);
    var g = vec2<f32>(c, c);
    if (filter_at(x, y) != 1u) {
        g.x = estimate(c, mos(x - 1, y), mos(x + 1, y), mos(x - 2, y), mos(x + 2, y));
        g.y = estimate(c, mos(x, y - 1), mos(x, y + 1), mos(x, y - 2), mos(x, y + 2));
    }
    tmp[i] = g.x;
    tmp[plane(1u) + i] = g.y;
}

// The mosaic less candidate k's green at a position.
fn difference(k: u32, x: i32, y: i32) -> f32 {
    return mos(x, y) - tmp[plane(k) + at(x, y)];
}

fn lab_f(t: f32) -> f32 {
    if (t > 0.008856) {
        return cube_root(t);
    }
    return 7.787 * t + 16.0 / 116.0;
}

fn to_lab(c: vec3<f32>) -> vec3<f32> {
    let xyz = vec3<f32>(dot(raw_ahd_to_xyz(0u), c), dot(raw_ahd_to_xyz(1u), c), dot(raw_ahd_to_xyz(2u), c)) / raw_ahd_white();
    let x = lab_f(xyz.x);
    let y = lab_f(xyz.y);
    let z = lab_f(xyz.z);
    return vec3<f32>(116.0 * y - 16.0, 500.0 * (x - y), 200.0 * (y - z));
}

fn candidates(i: u32, x: i32, y: i32) {
    let own = filter_at(x, y);
    for (var k = 0u; k < 2u; k++) {
        let g = tmp[plane(k) + i];
        var c = vec3<f32>(g, g, g);
        if (own == 1u) {
            c[filter_at(x + 1, y)] = g + (difference(k, x - 1, y) + difference(k, x + 1, y)) * 0.5;
            c[filter_at(x, y + 1)] = g + (difference(k, x, y - 1) + difference(k, x, y + 1)) * 0.5;
        } else {
            c[own] = mos(x, y);
            c[2u - own] = g
                + (difference(k, x - 1, y - 1) + difference(k, x + 1, y - 1) + difference(k, x - 1, y + 1) + difference(k, x + 1, y + 1)) * 0.25;
        }
        put_triple(RGB + 3u * k, i, c);
        put_triple(LAB + 3u * k, i, to_lab(c));
    }
}

// How far apart two CIELAB values are: lightness, and chroma squared.
fn apart(a: vec3<f32>, b: vec3<f32>) -> vec2<f32> {
    let d = a - b;
    return vec2<f32>(abs(d.x), d.y * d.y + d.z * d.z);
}

fn homogeneity(i: u32, x: i32, y: i32) {
    // Left, right, up, down of each candidate, measured once: the bounds
    // are two of these very values, and are met by them exactly.
    var near = array<u32, 4>(at(x - 1, y), at(x + 1, y), at(x, y - 1), at(x, y + 1));
    var d: array<vec2<f32>, 8>;
    for (var k = 0u; k < 2u; k++) {
        let own = triple(LAB + 3u * k, i);
        for (var j = 0u; j < 4u; j++) {
            d[4u * k + j] = apart(own, triple(LAB + 3u * k, near[j]));
        }
    }
    let bound = min(max(d[0], d[1]), max(d[6], d[7]));
    for (var k = 0u; k < 2u; k++) {
        var n = 0.0;
        for (var j = 0u; j < 4u; j++) {
            let v = d[4u * k + j];
            if (v.x <= bound.x && v.y <= bound.y) {
                n += 1.0;
            }
        }
        tmp[plane(EVEN + k) + i] = n;
    }
}

fn keep(i: u32, x: i32, y: i32) {
    let o = out_desc();
    let col = raw_ahd_x0() + x;
    let row = raw_ahd_y0() + y;
    if (x < MARGIN || y < MARGIN || x + MARGIN >= i32(raw_ahd_bw()) || y + MARGIN >= i32(raw_ahd_bh()) || !inside(o, col, row)) {
        return;
    }
    var sum = vec2<f32>(0.0, 0.0);
    for (var dy = -1; dy <= 1; dy++) {
        for (var dx = -1; dx <= 1; dx++) {
            let j = at(x + dx, y + dy);
            sum += vec2<f32>(tmp[plane(EVEN) + j], tmp[plane(EVEN + 1u) + j]);
        }
    }
    let across = triple(RGB, i);
    let down = triple(RGB + 3u, i);
    var c = (across + down) * 0.5;
    if (sum.x > sum.y) {
        c = across;
    } else if (sum.y > sum.x) {
        c = down;
    }
    put_rgb(pixel_of(o, col, row), c);
}

fn kernel(i: u32) {
    let x = i32(i % raw_ahd_bw());
    let y = i32(i / raw_ahd_bw());
    switch raw_ahd_pass() {
        case 0u: {
            greens(i, x, y);
        }
        case 1u: {
            candidates(i, x, y);
        }
        case 2u: {
            homogeneity(i, x, y);
        }
        default: {
            keep(i, x, y);
        }
    }
}
