
// darktable's inpaint opposed (`bands::chroma` and `bands::mosaic_step`):
// src0 the mosaic on the sensor's own scale, balanced here as it is read.
// `pass` 0 sums, for `span` photosites a thread, each colour's distance from its
// opposed colours over the unclipped photosites within 2 of a clipped one
// (dst: three sums, three counts a thread); 1 adds `span` of those sums
// (on src0) into one; 2 rebuilds the clipped photosites with the chroma
// those make (on src1). The CPU sums in f64, this in f32 as a tree.
// Counts: flags[0] the clipped photosites, [1] the rebuilt.
const OPPOSED_CLIP: f32 = 0.987;
const OPPOSED_DARK: f32 = 0.03;
const OPPOSED_BORDER: i32 = 2;

fn balanced(row: i32, col: i32) -> f32 {
    return photosite(row, col) * mosaic_gains()[colour(row, col)];
}

// `bands::opposed_at`: the mean of the other two colours' 3 x 3 cube roots,
// cubed.
fn opposed_at(row: i32, col: i32, c: u32) -> f32 {
    var sum = vec3<f32>(0.0, 0.0, 0.0);
    var n = vec3<f32>(0.0, 0.0, 0.0);
    for (var y = max(row - 1, 0); y < min(row + 2, i32(mosaic_h())); y++) {
        for (var x = max(col - 1, 0); x < min(col + 2, i32(mosaic_w())); x++) {
            let k = colour(y, x);
            sum[k] += max(balanced(y, x), 0.0);
            n[k] += 1.0;
        }
    }
    var roots = 0.0;
    for (var k = 0u; k < 3u; k++) {
        if (k != c && n[k] > 0.0) {
            roots += cube_root(sum[k] / n[k]);
        }
    }
    let m = 0.5 * roots;
    return m * m * m;
}

fn beside_clipped(row: i32, col: i32) -> bool {
    for (var y = max(row - OPPOSED_BORDER, 0); y <= min(row + OPPOSED_BORDER, i32(mosaic_h()) - 1); y++) {
        for (var x = max(col - OPPOSED_BORDER, 0); x <= min(col + OPPOSED_BORDER, i32(mosaic_w()) - 1); x++) {
            if (photosite(y, x) >= OPPOSED_CLIP) {
                return true;
            }
        }
    }
    return false;
}

fn kernel(i: u32) {
    let w = mosaic_w();
    if (raw_opposed_pass() == 2u) {
        let row = i32(i / w);
        let col = i32(i % w);
        let v = balanced(row, col);
        dst[i] = v;
        if (photosite(row, col) >= OPPOSED_CLIP) {
            let c = colour(row, col);
            var chroma = 0.0;
            if (src_value(1u, 3u + c) > 0.0) {
                chroma = src_value(1u, c) / src_value(1u, 3u + c);
            }
            let candidate = opposed_at(row, col, c) + chroma;
            if (candidate > v) {
                dst[i] = candidate;
                atomicAdd(&flags[1], 1u);
            }
        }
        return;
    }
    let first = i * raw_opposed_span();
    let end = min(first + raw_opposed_span(), raw_opposed_items());
    var sum = vec3<f32>(0.0, 0.0, 0.0);
    var n = vec3<f32>(0.0, 0.0, 0.0);
    var clipped = 0u;
    for (var k = first; k < end; k++) {
        if (raw_opposed_pass() == 1u) {
            sum += vec3<f32>(src_value(0u, 6u * k), src_value(0u, 6u * k + 1u), src_value(0u, 6u * k + 2u));
            n += vec3<f32>(src_value(0u, 6u * k + 3u), src_value(0u, 6u * k + 4u), src_value(0u, 6u * k + 5u));
            continue;
        }
        let row = i32(k / w);
        let col = i32(k % w);
        if (photosite(row, col) >= OPPOSED_CLIP) {
            clipped += 1u;
            continue;
        }
        let c = colour(row, col);
        let v = balanced(row, col);
        if (v > OPPOSED_DARK * mosaic_gains()[c] && beside_clipped(row, col)) {
            sum[c] += v - opposed_at(row, col, c);
            n[c] += 1.0;
        }
    }
    if (clipped > 0u) {
        atomicAdd(&flags[0], clipped);
    }
    for (var c = 0u; c < 3u; c++) {
        dst[6u * i + c] = sum[c];
        dst[6u * i + 3u + c] = n[c];
    }
}
