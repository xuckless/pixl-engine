
// The mosaic template: a RAW develop's kernels, `kernel(i)` once a thread
// over a grid each kernel states. Rows and columns are the developed area's
// (its corner is 0, 0); the template's fields name the filter array seen
// from there, the area's size and the white balance's gains.

// The colour of photosite (row, col), neither negative: `Cfa::colour`.
fn colour(row: i32, col: i32) -> u32 {
    let k = (u32(row) % mosaic_tile_h()) * mosaic_tile_w() + u32(col) % mosaic_tile_w();
    return (p[mosaic_tile_at() + k / 16u] >> (2u * (k % 16u))) & 3u;
}

// The mosaic a kernel reads, on src0.
fn photosite(row: i32, col: i32) -> f32 {
    return src_value(0u, u32(row) * mosaic_w() + u32(col));
}

// `demosaic::mean_around`: the mean of colour c's photosites in the 3 x 3,
// or the 5 x 5 or 7 x 7 where the frame's corner leaves none.
fn mean_around(row: i32, col: i32, c: u32) -> f32 {
    let w = i32(mosaic_w());
    let h = i32(mosaic_h());
    for (var reach = 1; reach <= 3; reach++) {
        var sum = 0.0;
        var n = 0u;
        for (var y = max(row - reach, 0); y < min(row + reach + 1, h); y++) {
            for (var x = max(col - reach, 0); x < min(col + reach + 1, w); x++) {
                if (colour(y, x) == c) {
                    sum += photosite(y, x);
                    n += 1u;
                }
            }
        }
        if (n > 0u) {
            return sum / f32(n);
        }
    }
    return 0.0;
}

// The three colours at a photosite from the mosaic alone: its own, and the
// others' `mean_around` (`demosaic::fill_border`).
fn plain_rgb(row: i32, col: i32) -> vec3<f32> {
    let own = colour(row, col);
    var px = vec3<f32>(0.0, 0.0, 0.0);
    for (var c = 0u; c < 3u; c++) {
        if (c == own) {
            px[c] = photosite(row, col);
        } else {
            px[c] = mean_around(row, col, c);
        }
    }
    return px;
}

// Rust's `cbrt` of a value above 0: `pow`, then one Newton step.
fn cube_root(v: f32) -> f32 {
    if (v <= 0.0) {
        return 0.0;
    }
    let r = pow(v, 1.0 / 3.0);
    return r - (r * r * r - v) / (3.0 * r * r);
}

// Threads run in the 2-D grid of 256-wide groups.
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let i = thread_index(gid, groups);
    if (i >= p[0]) {
        return;
    }
    kernel(i);
}
