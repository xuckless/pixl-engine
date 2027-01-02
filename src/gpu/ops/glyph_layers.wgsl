// `GlyphColourLayers`: source 0 holds, for each tile of 64 pixels of the
// picture, where its steps begin (and, one past the last, where they end),
// those steps in order, and the steps, eight words each: a kind, two words
// and four numbers.
//   0 fill     where its flats begin, how many; straight colour, alpha
//   1 clip     where its flats begin, how many
//   2 unclip
//   3 layer    how it will meet what is under it
//   4 unlayer
//   5 paint    straight colour, alpha
//   6 paint    where its gradient lies
//   7 picture  where its straight RGBA lies; its rectangle
// The packer refuses a glyph nested deeper than the stacks here.
const GLYPH_DEPTH: u32 = 16u;

fn flat_data(i: u32) -> f32 {
    return src_value(0u, i);
}

fn glyph_rgba(at: u32) -> vec4<f32> {
    return vec4<f32>(src_value(0u, at), src_value(0u, at + 1u), src_value(0u, at + 2u), src_value(0u, at + 3u));
}

fn glyph_over(under: vec4<f32>, top: vec4<f32>) -> vec4<f32> {
    return top + under * (1.0 - top.w);
}

fn glyph_kept(k: u32, other: f32) -> f32 {
    switch k {
        case 0u: {
            return 0.0;
        }
        case 1u: {
            return 1.0;
        }
        case 2u: {
            return other;
        }
        default: {
            return 1.0 - other;
        }
    }
}

// `Meeting::meet`: under 16 the parts kept of the source and, times 4, of the
// backdrop; from 16 on a blend mode.
fn glyph_meet(how: u32, backdrop: vec4<f32>, source: vec4<f32>, cover: f32) -> vec4<f32> {
    var met = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    if (how < 16u) {
        met = source * glyph_kept(how & 3u, backdrop.w) + backdrop * glyph_kept(how >> 2u, source.w);
        met.w = min(met.w, 1.0);
    } else {
        let none = vec3<f32>(0.0, 0.0, 0.0);
        let behind = select(none, backdrop.xyz / backdrop.w, backdrop.w > 0.0);
        let own = select(none, source.xyz / source.w, source.w > 0.0);
        let mixed = vec4<f32>(blend_rgb(how - 16u, behind, own), 1.0);
        met = source * (1.0 - backdrop.w) + backdrop * (1.0 - source.w) + mixed * (source.w * backdrop.w);
    }
    return backdrop + (met - backdrop) * cover;
}

// `GradientShape::along`: how far along its colour line `p` is, and whether
// it paints there. A gradient's words: its shape (0 linear, 1 radial, 2
// sweep), how it extends (0 pad, 1 repeat, 2 reflect), its stops' count, the
// way back to its units, the shape's six numbers, the stops.
fn glyph_along(at: u32, p: vec2<f32>) -> vec2<f32> {
    let a = vec2<f32>(src_value(0u, at + 9u), src_value(0u, at + 10u));
    let b = vec2<f32>(src_value(0u, at + 11u), src_value(0u, at + 12u));
    let none = vec2<f32>(0.0, 0.0);
    switch src0[at] {
        case 0u: {
            let long = dot(b, b);
            if (long > 0.0) {
                return vec2<f32>(dot(p - a, b) / long, 1.0);
            }
            return none;
        }
        case 1u: {
            let r0 = src_value(0u, at + 13u);
            let dr = src_value(0u, at + 14u) - r0;
            let c = b - a;
            let d = p - a;
            let u = dot(c, c) - dr * dr;
            let v = dot(d, c) + r0 * dr;
            let w = dot(d, d) - r0 * r0;
            var roots = vec2<f32>(0.0, 0.0);
            var real = vec2<bool>(false, false);
            if (u == 0.0) {
                roots.x = w / (2.0 * v);
                real.x = v != 0.0;
            } else if (v * v - u * w >= 0.0) {
                let root = sqrt(v * v - u * w);
                let one = (v + root) / u;
                let two = (v - root) / u;
                roots = vec2<f32>(max(one, two), min(one, two));
                real = vec2<bool>(true, true);
            }
            if (real.x && r0 + roots.x * dr >= 0.0) {
                return vec2<f32>(roots.x, 1.0);
            }
            if (real.y && r0 + roots.y * dr >= 0.0) {
                return vec2<f32>(roots.y, 1.0);
            }
            return none;
        }
        default: {
            let first = b.x;
            let last = b.y;
            if (first == last) {
                return none;
            }
            let d = p - a;
            let angle = select(atan2(d.y, d.x), 0.0, d.x == 0.0 && d.y == 0.0);
            return vec2<f32>((fract(angle / 6.283185307) - first) / (last - first), 1.0);
        }
    }
}

// `Brush::at` of a gradient, premultiplied.
fn glyph_gradient(at: u32, q: vec2<f32>) -> vec4<f32> {
    let p = vec2<f32>(
        src_value(0u, at + 3u) * q.x + src_value(0u, at + 5u) * q.y + src_value(0u, at + 7u),
        src_value(0u, at + 4u) * q.x + src_value(0u, at + 6u) * q.y + src_value(0u, at + 8u),
    );
    let found = glyph_along(at, p);
    if (found.y == 0.0) {
        return vec4<f32>(0.0, 0.0, 0.0, 0.0);
    }
    let stops = at + 15u;
    let n = src0[at + 2u];
    let first = src_value(0u, stops);
    let long = src_value(0u, stops + 5u * (n - 1u)) - first;
    var t = found.x;
    if (long > 0.0 && src0[at + 1u] == 1u) {
        t = first + (t - first) - long * floor((t - first) / long);
    } else if (long > 0.0 && src0[at + 1u] == 2u) {
        let u = (t - first) - 2.0 * long * floor((t - first) / (2.0 * long));
        t = first + min(u, 2.0 * long - u);
    }
    // The first stop past `t`.
    var lo = 0u;
    var hi = n;
    while (lo < hi) {
        let middle = (lo + hi) / 2u;
        if (src_value(0u, stops + 5u * middle) <= t) {
            lo = middle + 1u;
        } else {
            hi = middle;
        }
    }
    if (lo == 0u) {
        return glyph_rgba(stops + 1u);
    }
    let before = stops + 5u * (lo - 1u);
    let from_colour = glyph_rgba(before + 1u);
    if (lo == n) {
        return from_colour;
    }
    let after = stops + 5u * lo;
    let part = (t - src_value(0u, before)) / (src_value(0u, after) - src_value(0u, before));
    return from_colour + (glyph_rgba(after + 1u) - from_colour) * part;
}

fn body(i: u32, x: i32, y: i32) {
    let p = (vec2<f32>(f32(x), f32(y)) + vec2<f32>(0.5, 0.5)) / glyph_layers_per_canvas();
    let pix = vec2<f32>(0.5, 0.5) / glyph_layers_per_canvas();
    let d = out_desc();
    let tile = (i / d.w) / 64u * ((d.w + 63u) / 64u) + (i % d.w) / 64u;
    var clips: array<f32, 16>;
    var held: array<vec4<f32>, 16>;
    var outside: array<f32, 16>;
    var meets: array<u32, 16>;
    var clip = 0u;
    var layer = 0u;
    var cover = 1.0;
    var c = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    for (var k = src0[tile]; k < src0[tile + 1u]; k++) {
        let at = src0[k];
        switch src0[at] {
            case 0u: {
                let ink = glyph_rgba(at + 3u);
                let a = fill_cov(p, pix, src0[at + 1u], src0[at + 2u], 0u, 0u) * ink.w * cover;
                if (a > 0.0) {
                    c = glyph_over(c, vec4<f32>(ink.xyz * a, a));
                }
            }
            case 1u: {
                clips[min(clip, GLYPH_DEPTH - 1u)] = cover;
                clip += 1u;
                if (cover > 0.0) {
                    cover *= fill_cov(p, pix, src0[at + 1u], src0[at + 2u], 0u, 0u);
                }
            }
            case 2u: {
                clip -= 1u;
                cover = clips[min(clip, GLYPH_DEPTH - 1u)];
            }
            case 3u: {
                let n = min(layer, GLYPH_DEPTH - 1u);
                held[n] = c;
                outside[n] = cover;
                meets[n] = src0[at + 1u];
                layer += 1u;
                c = vec4<f32>(0.0, 0.0, 0.0, 0.0);
                cover = 1.0;
            }
            case 4u: {
                layer -= 1u;
                let n = min(layer, GLYPH_DEPTH - 1u);
                c = glyph_meet(meets[n], held[n], c, outside[n]);
                cover = outside[n];
            }
            case 5u: {
                let ink = glyph_rgba(at + 3u);
                c = glyph_over(c, vec4<f32>(ink.xyz * ink.w, ink.w) * cover);
            }
            case 6u: {
                if (cover > 0.0) {
                    c = glyph_over(c, glyph_gradient(src0[at + 1u], p) * cover);
                }
            }
            default: {
                let px = x - bitcast<i32>(src0[at + 3u]);
                let py = y - bitcast<i32>(src0[at + 4u]);
                let w = i32(src0[at + 5u]);
                if (px >= 0 && py >= 0 && px < w && py < i32(src0[at + 6u])) {
                    let ink = glyph_rgba(src0[at + 1u] + 4u * u32(py * w + px));
                    c = glyph_over(c, vec4<f32>(ink.xyz * ink.w, ink.w));
                }
            }
        }
    }
    put_rgb(i, select(vec3<f32>(0.0, 0.0, 0.0), c.xyz / c.w, c.w > 0.0));
    put_alpha(i, c.w);
}
