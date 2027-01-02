// The grade's ops that read past a pixel, and what they share (`spatial.rs`
// packs their words): a plane blurred, summed and mixed back into the
// picture; Sharpen, LocalContrast, Defringe, MotionBlur, Halation and Bloom
// (`detail.rs`, `effects.rs`, `glow.rs`), Qualifier's key
// (`grade_run::qualifier_key`) and Denoise's bands (`denoise.rs`). A plane is
// the rectangle's, at an offset in `planes`; box means are `dehaze.wgsl`'s.

// A plane under a mirrored kernel, along a row or (`down` 1) a column, its
// taps `hole` samples apart.
// p: [n, src, dst, w, h, down, hole, radius], then 2 radius + 1 weights.
@compute @workgroup_size(256)
fn plane_blur(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let t = pixel_index(gid, groups);
    let w = p[3];
    let pixel = block_pixel(t, w, vec2<u32>(32u, 8u));
    let x = pixel.x;
    let y = pixel.y;
    if (t >= p[0] || x >= w || y >= p[4]) {
        return;
    }
    let i = y * w + x;
    let radius = i32(p[7]);
    let hole = i32(p[6]);
    // The sample's place on its line, the line's length, and its first word.
    var at = i32(x);
    var len = i32(w);
    var line = p[1] + y * w;
    var along = 1u;
    if (p[5] == 1u) {
        at = i32(y);
        len = i32(p[4]);
        line = p[1] + x;
        along = w;
    }
    var sum = 0.0;
    if (at - radius * hole >= 0 && at + radius * hole < len) {
        // No tap is past an end, so none is mirrored: each is one step on.
        var tap = line + u32(at - radius * hole) * along;
        let step = u32(hole) * along;
        for (var k = 0u; k <= 2u * u32(radius); k++) {
            sum += word(8u + k) * planes[tap];
            tap += step;
        }
    } else {
        for (var j = -radius; j <= radius; j++) {
            sum += word(u32(8 + radius + j)) * planes[line + u32(mirrored(at + j * hole, len)) * along];
        }
    }
    planes[p[2] + i] = sum;
}

// The picture under a mirrored kernel, its three channels at once
// (`detail::blurred`'s two walks): along the rows into three interleaved
// planes, then down the columns of those back into the picture as
// `keep · v + gain · blur + add`. p: [n, planes, w, h, radius, keep, gain,
// add], then 2 radius + 1 weights.
@compute @workgroup_size(256)
fn picture_across(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let i = pixel_index(gid, groups);
    if (i >= p[0]) {
        return;
    }
    let w = p[2];
    let radius = i32(p[4]);
    let at = i32(i % w);
    let line = i - i % w;
    let inside = at - radius >= 0 && at + radius < i32(w);
    var sum = vec3<f32>(0.0, 0.0, 0.0);
    for (var j = -radius; j <= radius; j++) {
        var t = at + j;
        if (!inside) {
            t = mirrored(t, i32(w));
        }
        let k = (line + u32(t)) * 3u;
        sum += word(u32(8 + radius + j)) * vec3<f32>(px[k], px[k + 1u], px[k + 2u]);
    }
    let o = p[1] + i * 3u;
    planes[o] = sum.x;
    planes[o + 1u] = sum.y;
    planes[o + 2u] = sum.z;
}

@compute @workgroup_size(256)
fn picture_down(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let t = pixel_index(gid, groups);
    let w = p[2];
    let pixel = block_pixel(t, w, vec2<u32>(32u, 8u));
    if (t >= p[0] || pixel.x >= w || pixel.y >= p[3]) {
        return;
    }
    let h = i32(p[3]);
    let radius = i32(p[4]);
    let at = i32(pixel.y);
    let x = pixel.x;
    let i = pixel.y * w + x;
    let inside = at - radius >= 0 && at + radius < h;
    var sum = vec3<f32>(0.0, 0.0, 0.0);
    for (var j = -radius; j <= radius; j++) {
        var t = at + j;
        if (!inside) {
            t = mirrored(t, h);
        }
        let k = p[1] + (x + u32(t) * w) * 3u;
        sum += word(u32(8 + radius + j)) * vec3<f32>(planes[k], planes[k + 1u], planes[k + 2u]);
    }
    let o = i * 3u;
    let v = vec3<f32>(px[o], px[o + 1u], px[o + 2u]);
    let d = word(6u) * sum + word(7u);
    let out = word(5u) * v + d;
    px[o] = out.x;
    px[o + 1u] = out.y;
    px[o + 2u] = out.z;
}

// `detail::edge_mask`: a plane's central difference between two steps.
// p: [n, src, dst, w, h, lo, hi].
@compute @workgroup_size(256)
fn edge_ramp(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let i = pixel_index(gid, groups);
    if (i >= p[0]) {
        return;
    }
    let w = i32(p[3]);
    let h = i32(p[4]);
    let x = i32(i) % w;
    let y = i32(i) / w;
    let row = p[1] + u32(y * w);
    let gx = 0.5 * (planes[row + u32(mirrored(x + 1, w))] - planes[row + u32(mirrored(x - 1, w))]);
    let gy = 0.5 * (planes[p[1] + u32(mirrored(y + 1, h) * w + x)] - planes[p[1] + u32(mirrored(y - 1, h) * w + x)]);
    planes[p[2] + i] = fx_smoothstep(word(5u), word(6u), sqrt(gx * gx + gy * gy));
}

// `a · P + b · Q`. p: [n, P, Q, dst, a, b].
@compute @workgroup_size(256)
fn plane_sum(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let i = pixel_index(gid, groups);
    if (i >= p[0]) {
        return;
    }
    planes[p[3] + i] = word(4u) * planes[p[1] + i] + word(5u) * planes[p[2] + i];
}

// The picture and a plane: `keep · v + gain · P + add` on one channel, or
// (channel 3) on every one. p: [n, P, channel, keep, gain, add].
fn plane_mix(i: u32) {
    let d = word(op_at + 4u) * planes[p[op_at + 1u] + i] + word(op_at + 5u);
    let keep = word(op_at + 3u);
    let c = p[op_at + 2u];
    if (c == 3u) {
        pixel = fx_add(keep * pixel, vec3<f32>(d, d, d));
    } else {
        pixel[c] = keep * pixel[c] + d;
    }
}

// Sharpen's change added to every channel: the detail above the blur under
// the halo limiter, times the edge mask when there is one.
// p: [n, L, blurred, mask, masked, amount, limit].
fn sharpen_add(i: u32) {
    let hp = planes[p[op_at + 1u] + i] - planes[p[op_at + 2u] + i];
    let x = hp / word(op_at + 6u);
    let m = select(1.0, planes[p[op_at + 3u] + i], p[op_at + 4u] == 1u);
    let d = word(op_at + 5u) * m * hp / sqrt(1.0 + x * x);
    pixel = fx_add(pixel, vec3<f32>(d, d, d));
}

// LocalContrast on the guided filter's box-averaged coefficients.
// p: [n, L, a, b, amount, midtones, tones].
fn local_contrast(i: u32) {
    let l = planes[p[op_at + 1u] + i];
    let base = planes[p[op_at + 2u] + i] * l + planes[p[op_at + 3u] + i];
    let c = fx_tone(pixel, op_at + 6u);
    let weight = 1.0 - word(op_at + 5u) * (1.0 - 4.0 * c * (1.0 - c));
    let d = word(op_at + 4u) * weight * (l - base);
    pixel = fx_add(pixel, vec3<f32>(d, d, d));
}

// What a glow spreads: the light above the knee, or (`knee_only` 1) the knee.
// p: [n, dst, knee_only, lo, hi, luma (3), tones].
fn glow_knee(i: u32) {
    let knee = fx_smoothstep(word(op_at + 3u), word(op_at + 4u), fx_tone(pixel, op_at + 8u));
    let light = select(max(luma(pixel, op_at + 5u), 0.0), 1.0, p[op_at + 2u] == 1u);
    planes[p[op_at + 1u] + i] = knee * light;
}

// One channel under a glow's knee. p: [n, dst, knee, channel].
fn knee_channel(i: u32) {
    planes[p[op_at + 1u] + i] = planes[p[op_at + 2u] + i] * pixel[p[op_at + 3u]];
}

// Defringe. p: [n, L, edges, counter, purple's amount and hue (5), green's (5)].
fn defringe(i: u32) {
    let e = planes[p[op_at + 2u] + i];
    if (e <= 0.0) {
        return;
    }
    let hsv = rgb_to_hsv(pixel);
    if (hsv.y <= 0.0 || hsv.z <= 0.0) {
        return;
    }
    let purple = word(op_at + 4u) * key_hue(hsv.x, op_at + 5u);
    let green = word(op_at + 9u) * key_hue(hsv.x, op_at + 10u);
    let amount = e * max(purple, green);
    if (amount > 0.0) {
        pixel = chroma(pixel, planes[p[op_at + 1u] + i], 1.0 - amount);
        atomicAdd(&bad[tally + p[op_at + 3u]], 1u);
    }
}

// MotionBlur over the picture's three planes: the mean of the bilinear taps
// along the line, mirrored. An offset is split from the pixel before it is
// floored, so its fraction keeps its digits far from the origin.
// p: [n, P, w, h, taps, dx, dy, first, step].
fn motion_blur(i: u32) {
    let n = p[op_at];
    let w = i32(p[op_at + 2u]);
    let h = i32(p[op_at + 3u]);
    let x = i32(i) % w;
    let y = i32(i) / w;
    var sum = vec3<f32>(0.0, 0.0, 0.0);
    for (var k = 0u; k < p[op_at + 4u]; k++) {
        let off = word(op_at + 7u) + f32(k) * word(op_at + 8u);
        let tx = off * word(op_at + 5u);
        let ty = off * word(op_at + 6u);
        let fx = tx - floor(tx);
        let fy = ty - floor(ty);
        let x0 = x + i32(floor(tx));
        let y0 = y + i32(floor(ty));
        let xs = vec2<u32>(u32(mirrored(x0, w)), u32(mirrored(x0 + 1, w)));
        let ys = vec2<u32>(u32(mirrored(y0, h)), u32(mirrored(y0 + 1, h))) * u32(w);
        for (var c = 0u; c < 3u; c++) {
            let at = p[op_at + 1u] + c * n;
            let top = planes[at + ys.x + xs.x] * (1.0 - fx) + planes[at + ys.x + xs.y] * fx;
            let low = planes[at + ys.y + xs.x] * (1.0 - fx) + planes[at + ys.y + xs.y] * fx;
            sum[c] += top * (1.0 - fy) + low * fy;
        }
    }
    pixel = sum / f32(p[op_at + 4u]);
}

// ── Qualifier ───────────────────────────────────────────────────────────────

// The key, before its blur. p: [n, dst, invert, luma (3), bands (12)].
fn qualifier_key(i: u32) {
    let k = key_weight(pixel, true, luma(pixel, op_at + 3u), op_at + 6u);
    planes[p[op_at + 1u] + i] = select(k, 1.0 - k, p[op_at + 2u] == 1u);
}

// The correction (`primary`'s own words, when it is on) through the key, a
// blurred key's last trace snapped to 0 as `mask_raster::feather` does.
// p: [n, key, counter, on, primary's words].
fn qualified(i: u32) {
    let k = planes[p[op_at + 1u] + i];
    let m = select(min(k, 1.0), 0.0, k < 1e-6);
    if (m > 0.001) {
        atomicAdd(&bad[tally + p[op_at + 2u]], 1u);
    }
    if (m <= 0.0 || p[op_at + 3u] == 0u) {
        return;
    }
    let input = pixel;
    op_at += 4u;
    primary(i);
    op_at -= 4u;
    pixel = select(input + m * (pixel - input), pixel, m >= 1.0);
}

// ── Denoise ─────────────────────────────────────────────────────────────────

// `denoise::Tiling`'s rectangle `t` (origin, then size), `p[8]` a row of
// `p[6] × p[7]`, clipped to the `p[4] × p[5]` window.
fn noise_tile(t: u32) -> vec4<u32> {
    let tile = vec2<u32>(p[6], p[7]);
    let at = vec2<u32>(t % p[8], t / p[8]) * tile;
    return vec4<u32>(at, min(tile, vec2<u32>(p[4], p[5]) - at));
}

// The key's mean over each rectangle, an exact sum divided once
// (`fixed_mean`), as `f32` bits. p: [tiles, key, _, out, w, h, tw, th, cols].
@compute @workgroup_size(256)
fn noise_mean(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let t = pixel_index(gid, groups);
    if (t >= p[0]) {
        return;
    }
    let r = noise_tile(t);
    var sum = vec3<u32>(0u, 0u, 0u);
    for (var y = r.y; y < r.y + r.w; y++) {
        for (var x = r.x; x < r.x + r.z; x++) {
            sum = i96_add(sum, box_fixed(planes[p[1] + y * p[4] + x]));
        }
    }
    atomicStore(&words[p[3] + t], bitcast<u32>(fixed_mean(sum, r.z, r.w)));
}

var<workgroup> noise_counts: array<atomic<u32>, 256>;
var<workgroup> noise_found: u32;

// The median of `|A − next|` over each rectangle, a workgroup to each: the
// exact order statistic `(count − 1) / 2` of the samples' bits, found a byte
// at a time from the top by counting. A magnitude's bits order as its value
// does, and integer counts are out of fast math's reach (item 83).
// p: [tiles · 256, A, next, out, w, h, tw, th, cols].
@compute @workgroup_size(256)
fn noise_median(@builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let t = wid.x + wid.y * groups.x;
    if (t >= p[0] / 256u) {
        return;
    }
    let r = noise_tile(t);
    let count = r.z * r.w;
    // Read by thread 0 alone.
    var rank = (count - 1u) / 2u;
    var found = 0u;
    for (var k = 0u; k < 4u; k++) {
        let shift = 24u - 8u * k;
        atomicStore(&noise_counts[lid], 0u);
        workgroupBarrier();
        for (var i = lid; i < count; i += 256u) {
            let at = (r.y + i / r.z) * p[4] + r.x + i % r.z;
            let key = bitcast<u32>(planes[p[1] + at] - planes[p[2] + at]) & 0x7fffffffu;
            // Only those whose higher bytes are the answer's.
            if ((((key ^ found) >> shift) >> 8u) == 0u) {
                atomicAdd(&noise_counts[(key >> shift) & 255u], 1u);
            }
        }
        workgroupBarrier();
        if (lid == 0u) {
            var digit = 0u;
            for (; digit < 255u; digit++) {
                let n = atomicLoad(&noise_counts[digit]);
                if (rank < n) {
                    break;
                }
                rank -= n;
            }
            noise_found = found | (digit << shift);
        }
        found = workgroupUniformLoad(&noise_found);
    }
    if (lid == 0u) {
        atomicStore(&words[p[3] + t], found);
    }
}

// One band shrunk at its own noise and gathered: the garrote of A − next at
// `scale` times the key's amplitude among the bins; the first band finds each
// pixel's amplitude, keeps it in the key's place for the bands after and
// starts the sum, the last adds what is left. p: [n, A, next, key, sum,
// scale, first, last, bins], then the bins' levels and their amplitudes.
@compute @workgroup_size(256)
fn noise_band(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let i = pixel_index(gid, groups);
    if (i >= p[0]) {
        return;
    }
    var amp = planes[p[3] + i];
    if (p[6] == 1u) {
        let bins = p[8];
        let levels = 9u;
        let amps = levels + bins;
        let m = amp;
        var j = 0u;
        while (j < bins && word(levels + j) <= m) {
            j++;
        }
        amp = 0.0;
        if (bins > 0u) {
            if (j == 0u) {
                amp = word(amps);
            } else if (j >= bins) {
                amp = word(amps + bins - 1u);
            } else {
                let lo = word(levels + j - 1u);
                let hi = word(levels + j);
                let f = select(0.0, (m - lo) / (hi - lo), hi > lo);
                amp = word(amps + j - 1u) + f * (word(amps + j) - word(amps + j - 1u));
            }
        }
        planes[p[3] + i] = amp;
    }
    let t = word(5u) * amp;
    let next = planes[p[2] + i];
    let d = planes[p[1] + i] - next;
    var sum = select(planes[p[4] + i], 0.0, p[6] == 1u);
    if (d * d > t * t) {
        sum += d - t * t / d;
    }
    planes[p[4] + i] = select(sum, sum + next, p[7] == 1u);
}

// The channel the other two and the luminance give. p: [n, L, derived, a, b,
// a's weight over the derived one's, b's].
fn derived_channel(i: u32) {
    let l = planes[p[op_at + 1u] + i];
    pixel[p[op_at + 2u]] = l - (word(op_at + 5u) * (pixel[p[op_at + 3u]] - l) + word(op_at + 6u) * (pixel[p[op_at + 4u]] - l));
}

// ── PerceptualHsl and Density ───────────────────────────────────────────────

// `perceptual::Planned::apply` and `PlannedDensity::apply` in linear light,
// the stage left and entered around them; a pixel they leave keeps its bits.
// The chroma's weight is a smoothstep to `full`, or (`linear` 1) a line, and
// nothing below `neutral`. p: [n, counter, linear, full, neutral, to LMS (9),
// from LMS (9), to ICtCp (9), from ICtCp (9), bands (24: hue in degrees,
// saturation, stops), centres (8), leave (18), enter (18)].
fn ictcp_bands(i: u32) {
    let at = op_at + 5u;
    let lms = mat_at(at, move_through(pixel, op_at + 73u));
    if (lms.x < 0.0 || lms.y < 0.0 || lms.z < 0.0) {
        atomicAdd(&bad[tally + p[op_at + 1u]], 1u);
        return;
    }
    let ictcp = mat_at(at + 18u, vec3<f32>(ic_pq_signal(lms.x), ic_pq_signal(lms.y), ic_pq_signal(lms.z)));
    let c = length(ictcp.yz);
    if (!(c > word(op_at + 4u))) {
        return;
    }
    var w = min(c / word(op_at + 3u), 1.0);
    if (p[op_at + 2u] == 0u) {
        w = w * w * (3.0 - 2.0 * w);
    }
    let centres = op_at + 65u;
    let first = word(centres);
    let h = first + rem_euclid(degrees(atan2(ictcp.z, ictcp.y)) - first, 360.0);
    var k = 7u;
    for (var j = 1u; j < 8u; j++) {
        if (h <= word(centres + j)) {
            k = j - 1u;
            break;
        }
    }
    let lo = word(centres + k);
    let hi = select(first + 360.0, word(centres + k + 1u), k < 7u);
    let t = (h - lo) / (hi - lo);
    let bands = op_at + 41u;
    let a = bands + 3u * k;
    let b = bands + 3u * ((k + 1u) % 8u);
    let x = vec3<f32>(word(a), word(a + 1u), word(a + 2u));
    let y = vec3<f32>(word(b), word(b + 1u), word(b + 2u));
    let by = (x + t * (y - x)) * w;
    if (by.x == 0.0 && by.y == 0.0 && by.z == 0.0) {
        return;
    }
    let turn = radians(by.x);
    let scale = max(1.0 + by.y, 0.0);
    let ct = scale * (cos(turn) * ictcp.y - sin(turn) * ictcp.z);
    let cp = scale * (sin(turn) * ictcp.y + cos(turn) * ictcp.z);
    var i1 = ictcp.x;
    if (by.z != 0.0) {
        i1 = ic_pq_signal(ic_pq_nits(i1) * exp2(by.z));
    }
    let s = mat_at(at + 27u, vec3<f32>(i1, ct, cp));
    let out = mat_at(at + 9u, vec3<f32>(ic_pq_nits(s.x), ic_pq_nits(s.y), ic_pq_nits(s.z)));
    pixel = move_through(out, op_at + 91u);
}
