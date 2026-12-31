
// The graph family's bindings (the GPU executor, docs/engine/graph.md "The
// GPU executor"). A value on the device is one storage buffer of f32: an
// image's colour (`ch` samples a pixel, interleaved) then, when it has
// one, its alpha as its own plane; a plane's samples alone. Each dispatch
// binds its node's output (`dst`, read-write), up to three inputs (`src0..2`,
// read as u32 words and bitcast, so every bit is kept), a scratch (`tmp`)
// and the render's counters (`flags`). Seven storage buffers: inside
// WebGPU's default of eight per stage.
//
// Words (`p`): p[0] the dispatch's thread count; p[1..8] the output's
// descriptor; p[8..29] the three sources' (7 each); p[29] a word that is
// always 0 (`opaque()`); the spec's fields from p[30], through the
// accessors generated from its field list.

@group(0) @binding(0) var<storage, read> p: array<u32>;
@group(0) @binding(1) var<storage, read_write> dst: array<f32>;
@group(0) @binding(2) var<storage, read> src0: array<u32>;
@group(0) @binding(3) var<storage, read> src1: array<u32>;
@group(0) @binding(4) var<storage, read> src2: array<u32>;
@group(0) @binding(5) var<storage, read_write> tmp: array<f32>;
@group(0) @binding(6) var<storage, read_write> flags: array<atomic<u32>>;

fn word(i: u32) -> f32 {
    return bitcast<f32>(p[i]);
}

// `x` unchanged, through p[29] (0) where the compiler can't see it: Metal
// compiles with fast math (item 83), so an error-free or compensated sum
// passes every intermediate through here.
fn opaque(x: f32) -> f32 {
    return bitcast<f32>(bitcast<u32>(x) ^ p[29]);
}

// A value's rectangle on the canvas, its colour channels (0 for a plane),
// whether an alpha plane follows the colour, and whether it is bound.
struct Desc {
    x: i32,
    y: i32,
    w: u32,
    h: u32,
    ch: u32,
    alpha: u32,
    bound: u32,
}

fn desc(at: u32) -> Desc {
    return Desc(bitcast<i32>(p[at]), bitcast<i32>(p[at + 1u]), p[at + 2u], p[at + 3u], p[at + 4u], p[at + 5u], p[at + 6u]);
}

fn out_desc() -> Desc {
    return desc(1u);
}

fn src_desc(k: u32) -> Desc {
    return desc(8u + 7u * k);
}

// One thread's pixel, from the 2-D grid of 256-wide groups.
fn thread_index(gid: vec3<u32>, groups: vec3<u32>) -> u32 {
    return gid.x + gid.y * groups.x * 256u;
}

fn src_word(k: u32, i: u32) -> u32 {
    switch k {
        case 0u: {
            return src0[i];
        }
        case 1u: {
            return src1[i];
        }
        default: {
            return src2[i];
        }
    }
}

fn src_value(k: u32, i: u32) -> f32 {
    return bitcast<f32>(src_word(k, i));
}

fn inside(d: Desc, x: i32, y: i32) -> bool {
    return d.bound == 1u && x >= d.x && y >= d.y && x < d.x + i32(d.w) && y < d.y + i32(d.h);
}

fn pixel_of(d: Desc, x: i32, y: i32) -> u32 {
    return u32(y - d.y) * d.w + u32(x - d.x);
}

// Source k's channel c at canvas pixel (x, y): 0 outside it (a cut).
fn src_sample(k: u32, x: i32, y: i32, c: u32) -> f32 {
    let d = src_desc(k);
    if (!inside(d, x, y)) {
        return 0.0;
    }
    return src_value(k, pixel_of(d, x, y) * max(d.ch, 1u) + c);
}

// Source k's colour at (x, y) as three channels (a grey value in .x).
fn src_rgb(k: u32, x: i32, y: i32) -> vec3<f32> {
    let d = src_desc(k);
    if (!inside(d, x, y)) {
        return vec3<f32>(0.0, 0.0, 0.0);
    }
    let o = pixel_of(d, x, y) * d.ch;
    if (d.ch == 3u) {
        return vec3<f32>(src_value(k, o), src_value(k, o + 1u), src_value(k, o + 2u));
    }
    return vec3<f32>(src_value(k, o), 0.0, 0.0);
}

// Source k's colour at (x, y), a grey value as three equal channels.
fn src_colour(k: u32, x: i32, y: i32) -> vec3<f32> {
    let c = src_rgb(k, x, y);
    return select(c, c.xxx, src_desc(k).ch < 3u);
}

// Source k's alpha at (x, y): 0 outside it or unbound, 1 inside one with no
// alpha plane (`ImageValue::cut`).
fn src_alpha(k: u32, x: i32, y: i32) -> f32 {
    let d = src_desc(k);
    if (!inside(d, x, y)) {
        return 0.0;
    }
    if (d.alpha == 0u) {
        return 1.0;
    }
    return src_value(k, d.w * d.h * d.ch + pixel_of(d, x, y));
}

// Output pixel i's channel c, and its alpha.
fn put(i: u32, c: u32, v: f32) {
    dst[i * max(out_desc().ch, 1u) + c] = v;
}

fn put_rgb(i: u32, v: vec3<f32>) {
    let ch = out_desc().ch;
    dst[i * ch] = v.x;
    if (ch == 3u) {
        dst[i * 3u + 1u] = v.y;
        dst[i * 3u + 2u] = v.z;
    }
}

fn put_alpha(i: u32, a: f32) {
    let d = out_desc();
    if (d.alpha == 1u) {
        dst[d.w * d.h * d.ch + i] = a;
    }
}

fn get_rgb(i: u32) -> vec3<f32> {
    let ch = out_desc().ch;
    if (ch == 3u) {
        return vec3<f32>(dst[i * 3u], dst[i * 3u + 1u], dst[i * 3u + 2u]);
    }
    return vec3<f32>(dst[i], 0.0, 0.0);
}

fn get_alpha(i: u32) -> f32 {
    let d = out_desc();
    if (d.alpha == 1u) {
        return dst[d.w * d.h * d.ch + i];
    }
    return 1.0;
}
