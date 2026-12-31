
// `Highlights::Diffused`'s field (`bands::diffused`, `bands::fill`), in dst:
// a pyramid of cells of four (a chromaticity, its trust), each level half
// the last, then three clip weights a block of level 0 from `clip_at`.
// `pass` 0 reads the scaled mosaic (src0) into level 0's blocks; 1 makes
// the level at `to` (its size rounded up) of the trust-weighted 2 x 2 means
// of the level at `at`; 2 fills the level at `at` from the filled one at
// `to`; 3 fills the last level, one cell, from neutral.
const BLOCK: i32 = 6;
const OPPOSED_CLIP: f32 = 0.987;
const DIFFUSED_KNEE: f32 = 0.9;
const DARK: f32 = 0.03;
const NEUTRAL: vec3<f32> = vec3<f32>(1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0);

fn cell(at: u32) -> vec3<f32> {
    return vec3<f32>(dst[at], dst[at + 1u], dst[at + 2u]);
}

fn put_cell(at: u32, v: vec3<f32>) {
    dst[at] = v.x;
    dst[at + 1u] = v.y;
    dst[at + 2u] = v.z;
}

fn block(i: u32) {
    let w = raw_diffused_level_w();
    let x0 = raw_diffused_x0() + BLOCK * i32(i % w);
    let y0 = raw_diffused_y0() + BLOCK * i32(i / w);
    var clip = vec3<f32>(0.0, 0.0, 0.0);
    var n = vec3<f32>(0.0, 0.0, 0.0);
    var light = vec3<f32>(0.0, 0.0, 0.0);
    var weight = vec3<f32>(0.0, 0.0, 0.0);
    for (var y = max(y0, 0); y < min(y0 + BLOCK, i32(mosaic_h())); y++) {
        for (var x = max(x0, 0); x < min(x0 + BLOCK, i32(mosaic_w())); x++) {
            let v = photosite(y, x);
            let c = colour(y, x);
            let k = ramp(DIFFUSED_KNEE, OPPOSED_CLIP, v);
            clip[c] += k;
            n[c] += 1.0;
            light[c] += (1.0 - k) * v * mosaic_gains()[c];
            weight[c] += 1.0 - k;
        }
    }
    clip /= max(n, vec3<f32>(1.0, 1.0, 1.0));
    var chroma = NEUTRAL;
    var trust = 0.0;
    if (weight.x > 0.0 && weight.y > 0.0 && weight.z > 0.0) {
        let q = light / weight;
        let sum = q.x + q.y + q.z;
        let gains = mosaic_gains();
        if (sum >= DARK * (gains.x + gains.y + gains.z)) {
            chroma = max(q, vec3<f32>(0.0, 0.0, 0.0)) / sum;
            trust = 1.0 - max(max(clip.x, clip.y), clip.z);
        }
    }
    put_cell(raw_diffused_at() + 4u * i, chroma);
    dst[raw_diffused_at() + 4u * i + 3u] = trust;
    put_cell(raw_diffused_clip_at() + 3u * i, clip);
}

fn halve(i: u32) {
    let w = raw_diffused_level_w();
    let h = raw_diffused_level_h();
    let cw = (w + 1u) / 2u;
    var sum = vec3<f32>(0.0, 0.0, 0.0);
    var weight = 0.0;
    var count = 0.0;
    for (var k = 0u; k < 4u; k++) {
        let x = 2u * (i % cw) + k % 2u;
        let y = 2u * (i / cw) + k / 2u;
        if (x < w && y < h) {
            let at = raw_diffused_at() + 4u * (y * w + x);
            sum += dst[at + 3u] * cell(at);
            weight += dst[at + 3u];
            count += 1.0;
        }
    }
    var v = NEUTRAL;
    if (weight > 0.0) {
        v = sum / weight;
    }
    let to = raw_diffused_to() + 4u * i;
    put_cell(to, v);
    dst[to + 3u] = weight / count;
}

// The filled coarser level at this level's cell, bilinear.
fn coarser(i: u32) -> vec3<f32> {
    let w = raw_diffused_level_w();
    let cw = (w + 1u) / 2u;
    let ch = (raw_diffused_level_h() + 1u) / 2u;
    let fx = clamp((f32(i % w) + 0.5) / 2.0 - 0.5, 0.0, f32(cw - 1u));
    let fy = clamp((f32(i / w) + 0.5) / 2.0 - 0.5, 0.0, f32(ch - 1u));
    let x0 = u32(floor(fx));
    let y0 = u32(floor(fy));
    let x1 = min(x0 + 1u, cw - 1u);
    let y1 = min(y0 + 1u, ch - 1u);
    let at = raw_diffused_to();
    let a = cell(at + 4u * (y0 * cw + x0));
    let b = cell(at + 4u * (y0 * cw + x1));
    let c = cell(at + 4u * (y1 * cw + x0));
    let d = cell(at + 4u * (y1 * cw + x1));
    let top = a + (b - a) * (fx - f32(x0));
    let bottom = c + (d - c) * (fx - f32(x0));
    return top + (bottom - top) * (fy - f32(y0));
}

fn kernel(i: u32) {
    let at = raw_diffused_at() + 4u * i;
    switch raw_diffused_pass() {
        case 0u: {
            block(i);
        }
        case 1u: {
            halve(i);
        }
        case 2u: {
            let t = dst[at + 3u];
            put_cell(at, t * cell(at) + (1.0 - t) * coarser(i));
        }
        default: {
            let t = dst[at + 3u];
            put_cell(at, t * cell(at) + (1.0 - t) * NEUTRAL);
        }
    }
}
