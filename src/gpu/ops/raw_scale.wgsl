
// `raw_scene::scale`: src0 the stored samples (two 16-bit a word, low half
// first, or one f32), src1 the levels, dst the area's scaled mosaic.
// src1 opens with seven words for black and seven for white: the tile's
// width and height, where its values are, the per-row deltas' count and
// place, the per-column deltas' count and place.
fn level(k: u32, row: u32, col: u32) -> f32 {
    let h = 7u * k;
    var v = src_value(1u, src1[h + 2u] + (row % src1[h + 1u]) * src1[h] + col % src1[h]);
    if (row < src1[h + 3u]) {
        v += src_value(1u, src1[h + 4u] + row);
    }
    if (col < src1[h + 5u]) {
        v += src_value(1u, src1[h + 6u] + col);
    }
    return v;
}

// a / b, rounded as the CPU's division is but for rare last-bit ties: WGSL's
// own is off by up to 2.5 units, which would tip a demosaic's near-ties. The
// quotient's exact residual (Dekker's product, through `opaque`, item 83) is
// divided back in.
fn quotient(a: f32, b: f32) -> f32 {
    let q = a / b;
    let m = opaque(q * b);
    let qs = opaque(4097.0 * q);
    let bs = opaque(4097.0 * b);
    let qh = opaque(qs - opaque(qs - q));
    let bh = opaque(bs - opaque(bs - b));
    let ql = opaque(q - qh);
    let bl = opaque(b - bh);
    let e = opaque(opaque(opaque(opaque(qh * bh) - m) + opaque(qh * bl)) + opaque(ql * bh)) + opaque(ql * bl);
    return q + (opaque(a - m) - e) / b;
}

fn kernel(i: u32) {
    let row = raw_scale_y0() + i / mosaic_w();
    let col = raw_scale_x0() + i % mosaic_w();
    let at = row * raw_scale_stride() + col * raw_scale_per_pixel();
    var raw = 0.0;
    if (raw_scale_is_float() == 1u) {
        raw = src_value(0u, at);
    } else {
        raw = f32((src0[at / 2u] >> (16u * (at % 2u))) & 0xffffu);
    }
    let black = level(0u, row, col);
    dst[i] = quotient(raw - black, level(1u, row, col) - black);
}
