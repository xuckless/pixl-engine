
// `demosaic::ppg` (Lin's Patterned Pixel Grouping): src0 the mosaic.
// `pass` 0 makes green everywhere (dst, a plane); 1 the three colours of
// dst's rectangle from the mosaic and that green (src1). What a direction is
// chosen by goes through `opaque` step by step (item 83): fused or reordered,
// a near tie falls the other way than the CPU's.
const BAND: i32 = 3;

fn inner(row: i32, col: i32) -> bool {
    return row >= BAND && row + BAND < i32(mosaic_h()) && col >= BAND && col + BAND < i32(mosaic_w());
}

// The near green pulled to the far one and the site's own second difference.
fn pulled(near: f32, far: f32, c0: f32, beyond: f32) -> f32 {
    return opaque(opaque(opaque(opaque(near * 3.0) + far) + c0) - beyond) / 4.0;
}

fn green_at(row: i32, col: i32) -> f32 {
    let c0 = photosite(row, col);
    let gn = photosite(row - 1, col);
    let gs = photosite(row + 1, col);
    let gw = photosite(row, col - 1);
    let ge = photosite(row, col + 1);
    let cn = photosite(row - 2, col);
    let cs = photosite(row + 2, col);
    let cw = photosite(row, col - 2);
    let ce = photosite(row, col + 2);
    let ns = opaque(abs(gn - gs));
    let ew = opaque(abs(gw - ge));
    let n = opaque(opaque(abs(c0 - cn)) * 2.0 + ns);
    let e = opaque(opaque(abs(c0 - ce)) * 2.0 + ew);
    let w = opaque(opaque(abs(c0 - cw)) * 2.0 + ew);
    let s = opaque(opaque(abs(c0 - cs)) * 2.0 + ns);
    let least = min(min(min(n, e), w), s);
    if (n == least) {
        return pulled(gn, gs, c0, cn);
    }
    if (e == least) {
        return pulled(ge, gw, c0, ce);
    }
    if (w == least) {
        return pulled(gw, ge, c0, cw);
    }
    return pulled(gs, gn, c0, cs);
}

fn green(row: i32, col: i32) -> f32 {
    return src_value(1u, u32(row) * mosaic_w() + u32(col));
}

// Lin's hue transit.
fn hue(l1: f32, l2: f32, l3: f32, v1: f32, v3: f32) -> f32 {
    if ((l1 < l2 && l2 < l3) || (l1 > l2 && l2 > l3)) {
        return v1 + (v3 - v1) * (l2 - l1) / (l3 - l1);
    }
    return (v1 + v3) / 2.0 + (l2 * 2.0 - l1 - l3) / 4.0;
}

// The hue transit from (row - dr, col - dc) to (row + dr, col + dc).
fn across(row: i32, col: i32, dr: i32, dc: i32, g0: f32) -> f32 {
    return hue(
        green(row - dr, col - dc),
        g0,
        green(row + dr, col + dc),
        photosite(row - dr, col - dc),
        photosite(row + dr, col + dc),
    );
}

// The gradient along the diagonal whose near end is (row + dr, col + dc).
fn diagonal(row: i32, col: i32, dr: i32, dc: i32, c0: f32, g0: f32) -> f32 {
    var sum = opaque(abs(photosite(row + dr, col + dc) - photosite(row - dr, col - dc)));
    sum = opaque(sum + opaque(abs(photosite(row + 2 * dr, col + 2 * dc) - c0)));
    sum = opaque(sum + opaque(abs(c0 - photosite(row - 2 * dr, col - 2 * dc))));
    sum = opaque(sum + opaque(abs(green(row + dr, col + dc) - g0)));
    return opaque(sum + opaque(abs(g0 - green(row - dr, col - dc))));
}

fn kernel(i: u32) {
    let d = out_desc();
    let col = d.x + i32(i % d.w);
    let row = d.y + i32(i / d.w);
    let own = colour(row, col);
    if (raw_ppg_pass() == 0u) {
        if (own == 1u) {
            dst[i] = photosite(row, col);
        } else if (inner(row, col)) {
            dst[i] = green_at(row, col);
        } else {
            dst[i] = mean_around(row, col, 1u);
        }
        return;
    }
    if (!inner(row, col)) {
        put_rgb(i, plain_rgb(row, col));
        return;
    }
    let c0 = photosite(row, col);
    let g0 = green(row, col);
    var px = vec3<f32>(0.0, 0.0, 0.0);
    px[own] = c0;
    px.y = g0;
    if (own == 1u) {
        px[colour(row, col + 1)] = across(row, col, 0, 1, g0);
        px[colour(row + 1, col)] = across(row, col, 1, 0, g0);
    } else {
        let ne = diagonal(row, col, -1, 1, c0, g0);
        let nw = diagonal(row, col, -1, -1, c0, g0);
        px[2u - own] = across(row, col, 1, select(1, -1, ne < nw), g0);
    }
    put_rgb(i, px);
}
