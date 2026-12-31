
// `demosaic::markesteijn` (one pass), a tile of the CPU's own at a time: a
// sample depends on where its tile lies, so the tiles are the same 512 x
// 512 at the same corners. src0 the mosaic; the scratch holds the tile's
// four direction buffers (three each), their CIELAB (three each), their
// derivatives and their homogeneity. `pass` 0 to 7 are its steps in order,
// the last into dst; 8 fills dst within `band` of the area's edge from the
// mosaic alone.
const TS: i32 = 512;
const T: u32 = 262144u;
const LAB: u32 = 3145728u; // 12 T
const DRV: u32 = 6291456u; // 24 T
const HOMO: u32 = 7340032u; // 28 T
const BORDER: i32 = 8;

fn hexagon(row: i32, col: i32, n: u32) -> vec2<i32> {
    let w = p[raw_markesteijn_hex_at() + u32((row % 3) * 3 + col % 3) * 8u + n];
    return vec2<i32>(i32(w >> 8u) - 128, i32(w & 255u) - 128);
}

// A red or blue photosite's green bounds: the least and the largest of its
// hexagon, 0 within two photosites of the area's edge.
fn bounds(row: i32, col: i32) -> vec2<f32> {
    if (row < 2 || col < 2 || row + 2 >= i32(mosaic_h()) || col + 2 >= i32(mosaic_w())) {
        return vec2<f32>(0.0, 0.0);
    }
    var lo = 3.4e38;
    var hi = -3.4e38;
    for (var n = 0u; n < 6u; n++) {
        let o = hexagon(row, col, n);
        let g = photosite(row + o.x, col + o.y);
        lo = min(lo, g);
        hi = max(hi, g);
    }
    return vec2<f32>(lo, hi);
}

// `Image::chan` for a colour (0 to 2).
fn chan(row: i32, col: i32, c: u32) -> f32 {
    let own = colour(row, col);
    if (c == own) {
        return photosite(row, col);
    }
    if (c == 1u) {
        return bounds(row, col).x;
    }
    return 0.0;
}

fn chan_at(row: i32, col: i32, n: u32, k: i32, c: u32) -> f32 {
    let o = hexagon(row, col, n);
    return chan(row + k * o.x, col + k * o.y, c);
}

fn slot(d: u32, i: i32, c: u32) -> u32 {
    return 3u * (d * T + u32(i)) + c;
}

fn top() -> i32 {
    return i32(raw_markesteijn_top());
}

fn left() -> i32 {
    return i32(raw_markesteijn_left());
}

// The tile's rows and columns within the area.
fn rows() -> i32 {
    return min(top() + TS, i32(mosaic_h()) - 3) - top();
}

fn cols() -> i32 {
    return min(left() + TS, i32(mosaic_w()) - 3) - left();
}

fn within(r: i32, c: i32, edge: i32) -> bool {
    return r >= edge && c >= edge && r < rows() - edge && c < cols() - edge;
}

// Whether a row and a column are the solitary greens'.
fn solitary(row: i32, col: i32) -> vec2<bool> {
    return vec2<bool>((row - i32(raw_markesteijn_solitary_row())) % 3 == 0, (col - i32(raw_markesteijn_solitary_col())) % 3 == 0);
}

// Steps 1 and 2: the tile's copy of the mosaic, and green four ways.
fn green(i: i32, r: i32, c: i32) {
    var px = vec3<f32>(0.0, 0.0, 0.0);
    var g = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    if (within(r, c, 0)) {
        let row = top() + r;
        let col = left() + c;
        let f = colour(row, col);
        px[f] = photosite(row, col);
        if (f == 1u) {
            g = vec4<f32>(px.y, px.y, px.y, px.y);
        } else {
            let own = px[f];
            let b = bounds(row, col);
            let v = vec4<f32>(
                174.0 * (chan_at(row, col, 1u, 1, 1u) + chan_at(row, col, 0u, 1, 1u))
                    - 46.0 * (chan_at(row, col, 1u, 2, 1u) + chan_at(row, col, 0u, 2, 1u)),
                223.0 * chan_at(row, col, 3u, 1, 1u) + chan_at(row, col, 2u, 1, 1u) * 33.0
                    + 92.0 * (own - chan_at(row, col, 2u, -1, f)),
                164.0 * chan_at(row, col, 4u, 1, 1u) + 92.0 * chan_at(row, col, 4u, -2, 1u)
                    + 33.0 * (2.0 * own - chan_at(row, col, 4u, 3, f) - chan_at(row, col, 4u, -3, f)),
                164.0 * chan_at(row, col, 5u, 1, 1u) + 92.0 * chan_at(row, col, 5u, -2, 1u)
                    + 33.0 * (2.0 * own - chan_at(row, col, 5u, 3, f) - chan_at(row, col, 5u, -3, f)),
            );
            g = max(min(v / 256.0, vec4<f32>(b.y, b.y, b.y, b.y)), vec4<f32>(b.x, b.x, b.x, b.x));
            if (solitary(row, col).x) {
                g = g.yxwz;
            }
        }
    }
    for (var d = 0u; d < 4u; d++) {
        tmp[slot(d, i, 0u)] = px.x;
        tmp[slot(d, i, 1u)] = g[d];
        tmp[slot(d, i, 2u)] = px.z;
    }
}

// The first solitary row or column a tile fills.
fn first(start: i32, at: i32) -> i32 {
    return (start - at + 4) / 3 * 3 + at;
}

// Step 3a: red and blue at the solitary greens.
fn at_solitary(i: i32, r: i32, c: i32) {
    let row = top() + r;
    let col = left() + c;
    let here = solitary(row, col);
    if (!(here.x && here.y) || r >= rows() - 2 || c >= cols() - 2
        || row < first(top(), i32(raw_markesteijn_solitary_row()))
        || col < first(left(), i32(raw_markesteijn_solitary_col()))) {
        return;
    }
    var h = colour(row, col + 1);
    // Red's and blue's estimates of this step and the one before.
    var now = vec3<f32>(0.0, 0.0, 0.0);
    var last = vec3<f32>(0.0, 0.0, 0.0);
    var last_diff = 0.0;
    var buffer = 0u;
    var step_by = 1;
    for (var d = 0; d < 6; d++) {
        var diff = 0.0;
        last = now;
        for (var k = 0u; k < 2u; k++) {
            let off = step_by << k;
            let g1 = tmp[slot(buffer, i + off, 1u)];
            let g2 = tmp[slot(buffer, i - off, 1u)];
            let v1 = tmp[slot(buffer, i + off, h)];
            let v2 = tmp[slot(buffer, i - off, h)];
            let g = 2.0 * tmp[slot(buffer, i, 1u)] - g1 - g2;
            now[h] = g + v1 + v2;
            if (d > 1) {
                let e = g1 - g2 - v1 + v2;
                diff += e * e + g * g;
            }
            h ^= 2u;
        }
        let odd = d % 2 == 1;
        if (d > 1 && odd && last_diff < diff) {
            now = last;
        }
        last_diff = diff;
        if (d < 2 || odd) {
            tmp[slot(buffer, i, 0u)] = now.x / 2.0;
            tmp[slot(buffer, i, 2u)] = now.z / 2.0;
            buffer += 1u;
        }
        step_by = select(1, TS, step_by == 1);
        h ^= 2u;
    }
}

// Step 3b: blue at red photosites and red at blue. It reads the colour it
// writes only where the mosaic or step 3a holds it.
fn at_red_and_blue(i: i32, r: i32, c: i32) {
    let row = top() + r;
    let col = left() + c;
    let own = colour(row, col);
    if (own == 1u || !within(r, c, 3)) {
        return;
    }
    let f = 2u - own;
    let vertical = !solitary(row, col).x;
    let near = select(1, TS, vertical);
    let far = select(3 * TS, 3, vertical);
    for (var d = 0u; d < 4u; d++) {
        let g0 = tmp[slot(d, i, 1u)];
        var o = near;
        // dcraw's `(d ^ c) & 1`: the axis this buffer does not stand for.
        if (d < 2u && (d == 0u) == vertical) {
            let a = abs(g0 - tmp[slot(d, i + near, 1u)]) + abs(g0 - tmp[slot(d, i - near, 1u)]);
            let b = abs(g0 - tmp[slot(d, i + far, 1u)]) + abs(g0 - tmp[slot(d, i - far, 1u)]);
            o = select(far, near, a < 2.0 * b);
        }
        tmp[slot(d, i, f)] = (tmp[slot(d, i + o, f)] + tmp[slot(d, i - o, f)] + 2.0 * g0
            - tmp[slot(d, i + o, 1u)] - tmp[slot(d, i - o, 1u)]) / 2.0;
    }
}

// Step 3c: red and blue at the greens of the 2 x 2 blocks.
fn at_blocks(i: i32, r: i32, c: i32) {
    let row = top() + r;
    let col = left() + c;
    if (any(solitary(row, col)) || !within(r, c, 2)) {
        return;
    }
    for (var d = 0u; d < 4u; d++) {
        let a = hexagon(row, col, 2u * d);
        let b = hexagon(row, col, 2u * d + 1u);
        let j = i + a.x * TS + a.y;
        let k = i + b.x * TS + b.y;
        let g0 = tmp[slot(d, i, 1u)];
        let g1 = tmp[slot(d, j, 1u)];
        let g2 = tmp[slot(d, k, 1u)];
        for (var f = 0u; f < 3u; f += 2u) {
            let v1 = tmp[slot(d, j, f)];
            let v2 = tmp[slot(d, k, f)];
            if (j + k != 2 * i) {
                tmp[slot(d, i, f)] = (3.0 * g0 - 2.0 * g1 - g2 + 2.0 * v1 + v2) / 3.0;
            } else {
                tmp[slot(d, i, f)] = (2.0 * g0 - g1 - g2 + v1 + v2) / 2.0;
            }
        }
    }
}

fn lab_f(t: f32) -> f32 {
    if (t > 0.008856) {
        return cube_root(t);
    }
    return 7.787 * t + 16.0 / 116.0;
}

// Step 4: CIELAB, the derivative along each buffer's direction, and the
// neighbours within 8 times the least of the four.
fn lab(i: i32, r: i32, c: i32) {
    if (!within(r, c, 2)) {
        return;
    }
    for (var d = 0u; d < 4u; d++) {
        let v = vec3<f32>(tmp[slot(d, i, 0u)], tmp[slot(d, i, 1u)], tmp[slot(d, i, 2u)]);
        let x = lab_f(dot(raw_markesteijn_to_xyz(0u), v));
        let y = lab_f(dot(raw_markesteijn_to_xyz(1u), v));
        let z = lab_f(dot(raw_markesteijn_to_xyz(2u), v));
        tmp[LAB + slot(d, i, 0u)] = 116.0 * y - 16.0;
        tmp[LAB + slot(d, i, 1u)] = 500.0 * (x - y);
        tmp[LAB + slot(d, i, 2u)] = 200.0 * (y - z);
    }
}

fn second(d: u32, i: i32, f: i32, c: u32) -> f32 {
    return 2.0 * tmp[LAB + slot(d, i, c)] - tmp[LAB + slot(d, i + f, c)] - tmp[LAB + slot(d, i - f, c)];
}

fn derivative(i: i32, r: i32, c: i32) {
    var along = array<i32, 4>(1, TS, TS + 1, TS - 1);
    for (var d = 0u; d < 4u; d++) {
        var v = 0.0;
        if (within(r, c, 3)) {
            let g = second(d, i, along[d], 0u);
            let a = second(d, i, along[d], 1u) + g * 500.0 / 232.0;
            let b = second(d, i, along[d], 2u) - g * 500.0 / 580.0;
            v = g * g + a * a + b * b;
        }
        tmp[DRV + d * T + u32(i)] = v;
    }
}

fn homogeneity(i: i32, r: i32, c: i32) {
    let held = within(r, c, 4);
    var least = 3.4e38;
    for (var d = 0u; d < 4u; d++) {
        least = min(least, tmp[DRV + d * T + u32(i)]);
    }
    for (var d = 0u; d < 4u; d++) {
        var n = 0.0;
        if (held) {
            for (var k = 0; k < 9; k++) {
                let j = u32(i + (k / 3 - 1) * TS + k % 3 - 1);
                if (tmp[DRV + d * T + j] <= 8.0 * least) {
                    n += 1.0;
                }
            }
        }
        tmp[HOMO + d * T + u32(i)] = n;
    }
}

// The end of what a tile writes along an axis: the last tile's reaches into
// the band the border fills.
fn written(start: i32, len: i32) -> i32 {
    if (len - start < TS + 4) {
        return len - start + 2 - BORDER;
    }
    return TS - BORDER;
}

// Step 5: the mean of the buffers whose homogeneity over 5 x 5 is at least
// 7/8 of the largest, in integers.
fn mean_of_best(i: i32, r: i32, c: i32) {
    let row = top() + r;
    let col = left() + c;
    let o = out_desc();
    if (r < min(top(), BORDER) || c < min(left(), BORDER) || r >= written(top(), i32(mosaic_h()))
        || c >= written(left(), i32(mosaic_w())) || !inside(o, col, row)) {
        return;
    }
    var sums = vec4<u32>(0u, 0u, 0u, 0u);
    for (var d = 0u; d < 4u; d++) {
        var sum = 0.0;
        for (var y = max(r - 2, 0); y <= min(r + 2, TS - 1); y++) {
            for (var x = max(c - 2, 0); x <= min(c + 2, TS - 1); x++) {
                sum += tmp[HOMO + d * T + u32(y * TS + x)];
            }
        }
        sums[d] = u32(sum);
    }
    var most = max(max(sums.x, sums.y), max(sums.z, sums.w));
    most -= most >> 3u;
    var v = vec3<f32>(0.0, 0.0, 0.0);
    var n = 0.0;
    for (var d = 0u; d < 4u; d++) {
        if (sums[d] >= most) {
            v += vec3<f32>(tmp[slot(d, i, 0u)], tmp[slot(d, i, 1u)], tmp[slot(d, i, 2u)]);
            n += 1.0;
        }
    }
    v /= n;
    v[colour(row, col)] = photosite(row, col);
    put_rgb(pixel_of(o, col, row), v);
}

fn border(i: u32) {
    let o = out_desc();
    let col = o.x + i32(i % o.w);
    let row = o.y + i32(i / o.w);
    let band = i32(raw_markesteijn_band());
    if (row < band || col < band || row + band >= i32(mosaic_h()) || col + band >= i32(mosaic_w())) {
        put_rgb(i, plain_rgb(row, col));
    }
}

fn kernel(thread: u32) {
    let i = i32(thread);
    let r = i / TS;
    let c = i % TS;
    switch raw_markesteijn_pass() {
        case 0u: {
            green(i, r, c);
        }
        case 1u: {
            at_solitary(i, r, c);
        }
        case 2u: {
            at_red_and_blue(i, r, c);
        }
        case 3u: {
            at_blocks(i, r, c);
        }
        case 4u: {
            lab(i, r, c);
        }
        case 5u: {
            derivative(i, r, c);
        }
        case 6u: {
            homogeneity(i, r, c);
        }
        case 7u: {
            mean_of_best(i, r, c);
        }
        default: {
            border(thread);
        }
    }
}
