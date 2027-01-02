// A picture as an encoder's frame, by the CPU's formulas: `egress`'s move out of
// working light (`matrix`, the gamut, `curve`), then `frame::Encoded::write`.
// A thread makes one word of the frame, every sample that lies in it, so no two
// threads write one word. The words go through the atomic binding: a pair of
// samples is never handled as an f32.

// The pixel last worked out: a word holds several samples of one.
var<private> frame_last: u32 = 0xffffffffu;
var<private> frame_rgba: vec4<f32>;

// `hdr::compress_gamut` about the weights `l`.
fn frame_compressed(c: vec3<f32>, l: vec3<f32>) -> vec3<f32> {
    let y = dot(l, c);
    var v = c;
    if (y > 0.0 && y < 1.0) {
        var r = 0.0;
        for (var k = 0u; k < 3u; k++) {
            let d = c[k] - y;
            r = max(r, abs(d) / select(y, 1.0 - y, d > 0.0));
        }
        if (r > 0.8) {
            let out = 0.8 + 0.2 * (1.0 - exp(-(r - 0.8) / 0.2));
            v = y + (c - y) * (out / r);
        }
    }
    return clamp(v, vec3<f32>(0.0), vec3<f32>(1.0));
}

// Pixel (x, y)'s signal in the frame's own alpha, and its alpha.
fn frame_pixel(x: u32, y: u32) -> vec4<f32> {
    let d = src_desc(0u);
    let out = out_desc();
    let i = y * out.w + x;
    if (i == frame_last) {
        return frame_rgba;
    }
    frame_last = i;
    let at = vec2<i32>(out.x + i32(x), out.y + i32(y));
    var c = move_through(src_colour(0u, at.x, at.y), frame_pack_matrix());
    if (frame_pack_compress() == 1u) {
        c = frame_compressed(c, frame_pack_about());
    }
    c = curves_of(c, frame_pack_curve_at());
    if (frame_pack_hold() == 1u) {
        let h = frame_pack_held();
        c = clamp(c, vec3<f32>(h.x), vec3<f32>(h.y));
    }
    let a = clamp(src_alpha(0u, at.x, at.y), 0.0, 1.0);
    if (frame_pack_alpha_mode() == 2u) {
        c *= a;
    }
    frame_rgba = vec4<f32>(c, a);
    return frame_rgba;
}

fn frame_luma(c: vec3<f32>) -> f32 {
    let k = frame_pack_weights();
    return k.x * c.x + (1.0 - k.x - k.y) * c.y + k.y * c.z;
}

// `about`: the luma samples chroma sample i of a side of n is the mean of, and
// the weights of the three.
struct Tint {
    at: vec3<u32>,
    w: vec3<f32>,
}

fn frame_about(i: u32, n: u32, side: u32) -> Tint {
    let last = n - 1u;
    switch side {
        case 0u: {
            return Tint(vec3<u32>(i, i, i), vec3<f32>(1.0, 0.0, 0.0));
        }
        case 1u: {
            return Tint(vec3<u32>(max(2u * i, 1u) - 1u, min(2u * i, last), min(2u * i + 1u, last)), vec3<f32>(0.25, 0.5, 0.25));
        }
        default: {
            return Tint(vec3<u32>(min(2u * i, last), min(2u * i + 1u, last), 0u), vec3<f32>(0.5, 0.5, 0.0));
        }
    }
}

// `dither::noise` of sample i.
fn frame_unit(z: vec2<u32>) -> f32 {
    return f32(mix64(add64(z, vec2<u32>(0x7f4a7c15u, 0x9e3779b9u))).y >> 8u) / 16777216.0;
}

fn frame_noise(i: u32) -> f32 {
    if (frame_pack_dither() == 0u) {
        return 0.0;
    }
    let at = frame_pack_seed_at();
    let seed = vec2<u32>(p[at], p[at + 1u]);
    let twice = vec2<u32>(i << 1u, i >> 31u);
    return frame_unit(seed ^ twice) - frame_unit(seed ^ vec2<u32>(twice.x | 1u, twice.y));
}

// `Scale::code` and `FrameSample::store`: `s` its zero and span.
fn frame_store(v: f32, s: vec2<f32>, noise: f32) -> u32 {
    switch frame_pack_kind() {
        case 2u: {
            return pack2x16float(vec2<f32>(v, 0.0)) & 0xffffu;
        }
        case 3u: {
            return bitcast<u32>(v);
        }
        default: {
            // Halves go away from zero, as Rust's `round`.
            let code = v * s.y + s.x + noise;
            let low = floor(code);
            let whole = select(low, low + 1.0, code - low >= 0.5);
            return u32(clamp(whole, 0.0, frame_pack_top())) << frame_pack_shift();
        }
    }
}

// What a sample holds: where its row lies in the frame (a packing's sample
// `s_at` of it, else the sample that lies there), and its place for the noise. 0 where no
// component lies. One call of each part: a copy of them for each kind of sample
// takes the driver seconds to compile.
fn frame_sample(row_of: u32, s_at: u32, i: u32) -> u32 {
    let d = out_desc();
    var c = 0u;
    var x = 0u;
    var y = 0u;
    var chroma = false;
    for (; c < 4u; c++) {
        let o = frame_pack_planes_at() + 4u * c;
        let step = p[o + 3u];
        if (step == 0u || row_of < p[o]) {
            continue;
        }
        y = (row_of - p[o]) / p[o + 1u];
        var s = s_at;
        if (frame_pack_packed() == 0u) {
            s = (row_of - p[o] - y * p[o + 1u]) / frame_pack_size();
        }
        let first = p[o + 2u];
        if (s < first) {
            continue;
        }
        x = (s - first) / step;
        chroma = frame_pack_yuv() == 1u && (c == 1u || c == 2u);
        let size = select(vec2<u32>(d.w, d.h), vec2<u32>(frame_pack_chroma_w(), frame_pack_chroma_h()), chroma);
        if (x * step == s - first && x < size.x && y < size.y) {
            break;
        }
    }
    if (c == 4u) {
        return 0u;
    }
    // The pixels it is the mean of: the one, but for a halved chroma's.
    let rows = frame_about(y, d.h, select(0u, frame_pack_down(), chroma));
    let cols = frame_about(x, d.w, select(0u, frame_pack_across(), chroma));
    let k = frame_pack_weights();
    var v = 0.0;
    for (var t = 0u; t < select(1u, 9u, chroma); t++) {
        let w = rows.w[t / 3u] * cols.w[t % 3u];
        if (w > 0.0) {
            let q = frame_pixel(cols.at[t % 3u], rows.at[t / 3u]);
            var part = q[c];
            if (c < 3u && frame_pack_yuv() == 1u) {
                part = frame_luma(q.xyz);
                if (chroma) {
                    // Cb is (B - Y) / 2(1 - Kb), Cr as red.
                    part = select(q.x, q.z, c == 1u) - part;
                }
            }
            v += w * part;
        }
    }
    var scale = frame_pack_luma();
    var noise = 0.0;
    if (c == 3u) {
        scale = frame_pack_alpha();
        v = select(v, 1.0, frame_pack_alpha_mode() == 0u);
    } else {
        noise = frame_noise(i);
    }
    if (chroma) {
        scale = frame_pack_chroma();
        v /= 2.0 * (1.0 - select(k.x, k.y, c == 1u));
    }
    return frame_store(v, scale, noise);
}

// One pixel of four bytes, what `frame_sample` gives of each (`Build::Bytes`).
fn frame_bytes(i: u32) -> u32 {
    let d = out_desc();
    let planes = frame_pack_planes_at();
    let row = p[planes + 1u] / 4u;
    let y = i / row;
    let x = i - y * row;
    if (x >= d.w || y >= d.h) {
        return 0u;
    }
    let q = frame_pixel(x, y);
    var bits = 0u;
    for (var c = 0u; c < 4u; c++) {
        let o = planes + 4u * c;
        if (p[o + 3u] == 0u) {
            continue;
        }
        let first = p[o + 2u];
        var v = q[c];
        var scale = frame_pack_luma();
        var noise = 0.0;
        if (c == 3u) {
            scale = frame_pack_alpha();
            v = select(v, 1.0, frame_pack_alpha_mode() == 0u);
        } else {
            noise = frame_noise(4u * i + first);
        }
        bits |= frame_store(v, scale, noise) << (8u * first);
    }
    return bits;
}

fn body(i: u32, px: i32, py: i32) {
    if (!WHOLE) {
        atomicStore(&flags[i], frame_bytes(i));
        return;
    }
    // `Packed`: v210 holds three ten-bit codes to a word, twelve to a group of
    // four words; Y410 three and two bits of alpha; r210 three, big-endian.
    let packed = frame_pack_packed();
    let size = frame_pack_size();
    let words = max(p[frame_pack_planes_at() + 1u] / 4u, 1u);
    let y = i / words;
    let k = i - y * words;
    let in_word = select(3u, 4u, packed == 2u);
    let per_row = select(out_desc().w * in_word, (out_desc().w + 5u) / 6u * 12u, packed == 1u);
    var bits = 0u;
    for (var j = 0u; j < select(4u / size, in_word, packed != 0u); j++) {
        var row = 4u * i + j * size;
        var s = 0u;
        var at = 4u * i / size + j;
        if (packed != 0u) {
            row = 4u * y * words;
            s = k * in_word + j;
            at = y * per_row + s;
            // What fills the row up is clear.
            if (s >= per_row) {
                break;
            }
        }
        var code = frame_sample(row, s, at);
        var shift = j * select(8u * size, 10u, packed != 0u);
        if (packed == 2u && j == 3u) {
            code = (code + 170u) / 341u;
        }
        if (packed == 3u) {
            shift = 20u - 10u * j;
        }
        bits |= code << shift;
    }
    if (packed == 3u) {
        bits = (bits << 24u) | ((bits << 8u) & 0xff0000u) | ((bits >> 8u) & 0xff00u) | (bits >> 24u);
    }
    atomicStore(&flags[i], bits);
}
