// A decoder's buffer or a picture source's samples (`src0`: its bytes, four
// to a word) into linear PixlRGB, by the CPU's formulas: `frame::MemoryFrame::read` (codes, range, chroma
// siting, YUV's matrix), `PixelSource`'s premultiplication undone, then
// `pipeline::ingest`'s move (`move_through`).

fn frame_byte(k: u32) -> u32 {
    return (src0[k >> 2u] >> ((k & 3u) * 8u)) & 0xffu;
}

// Little-endian, at any byte.
fn frame_half(k: u32) -> u32 {
    return frame_byte(k) | (frame_byte(k + 1u) << 8u);
}

fn frame_word(k: u32) -> u32 {
    return frame_half(k) | (frame_half(k + 2u) << 16u);
}

// Component c's code at x of row y (`FrameSample::code`, and `unpack_v210`'s
// three codes to a word, twelve to a group of 16 bytes).
fn frame_code(c: u32, x: u32, y: u32) -> f32 {
    let o = frame_unpack_planes_at() + 4u * c;
    let row = p[o] + p[o + 1u] * y;
    let s = p[o + 2u] + p[o + 3u] * x;
    if (frame_unpack_v210() == 1u) {
        let w = frame_word(row + (s / 12u) * 16u + ((s % 12u) / 3u) * 4u);
        return f32((w >> (10u * (s % 3u))) & 0x3ffu);
    }
    switch frame_unpack_kind() {
        case 0u: {
            return f32(frame_byte(row + s));
        }
        case 1u: {
            return f32((frame_half(row + 2u * s) >> frame_unpack_shift()) & frame_unpack_mask());
        }
        case 2u: {
            return unpack2x16float(frame_half(row + 2u * s)).x;
        }
        default: {
            return bitcast<f32>(frame_word(row + 4u * s));
        }
    }
}

// `Scale::value`, `s` its zero and span.
fn frame_value(code: f32, s: vec2<f32>) -> f32 {
    return (code - s.x) / s.y;
}

// `between`: the two chroma samples about luma position i of n, and the
// second's weight.
struct Taps {
    low: u32,
    high: u32,
    t: f32,
}

fn frame_taps(i: u32, n: u32, side: u32) -> Taps {
    if (side == 0u) {
        return Taps(i, i, 0.0);
    }
    let place = f32(i) / 2.0 - select(0.25, 0.0, side == 1u);
    let low = floor(place);
    let last = f32(n - 1u);
    return Taps(u32(clamp(low, 0.0, last)), u32(clamp(low + 1.0, 0.0, last)), place - low);
}

// Chroma component c at column x, between its two rows.
fn frame_column(c: u32, x: u32, rows: Taps) -> f32 {
    let a = frame_value(frame_code(c, x, rows.low), frame_unpack_chroma());
    let b = frame_value(frame_code(c, x, rows.high), frame_unpack_chroma());
    return a + rows.t * (b - a);
}

fn frame_tint(c: u32, cols: Taps, rows: Taps) -> f32 {
    let left = frame_column(c, cols.low, rows);
    let right = frame_column(c, cols.high, rows);
    return left + cols.t * (right - left);
}

fn body(i: u32, x: i32, y: i32) {
    let ux = u32(x);
    let uy = u32(y);
    var v = vec3<f32>(frame_value(frame_code(0u, ux, uy), frame_unpack_luma()));
    if (frame_unpack_yuv() == 1u) {
        let rows = frame_taps(uy, frame_unpack_chroma_h(), frame_unpack_down());
        let cols = frame_taps(ux, frame_unpack_chroma_w(), frame_unpack_across());
        let cb = frame_tint(1u, cols, rows);
        let cr = frame_tint(2u, cols, rows);
        let k = frame_unpack_weights();
        let l = v.x;
        let r = l + 2.0 * (1.0 - k.x) * cr;
        let b = l + 2.0 * (1.0 - k.y) * cb;
        let g = (l - k.x * r - k.y * b) / (1.0 - k.x - k.y);
        v = clamp(vec3<f32>(r, g, b), vec3<f32>(0.0), vec3<f32>(1.0));
    } else if (frame_unpack_channels() == 3u) {
        v.y = frame_value(frame_code(1u, ux, uy), frame_unpack_luma());
        v.z = frame_value(frame_code(2u, ux, uy), frame_unpack_luma());
    }
    if (frame_unpack_alpha_mode() != 0u) {
        let a = frame_value(frame_code(3u, ux, uy), frame_unpack_alpha());
        if (frame_unpack_alpha_mode() == 2u) {
            v = select(vec3<f32>(0.0), v / a, a > 0.0);
        }
        put_alpha(i, a);
    }
    put_rgb(i, move_through(v, frame_unpack_move()));
}
