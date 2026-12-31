// `clipfx::chroma_key`, and with `stack` 1 `keying::keyer`'s steps after
// it. pass 0: the key, the dominance cut and the despill into dst, the alpha
// into the scratch too; 1: the edge cleanup of the scratch's alpha, the
// light wrap and the matched grain (keyed by the pixel's index).
fn uniform_of(k: u32, c: u32, draw: u32) -> f32 {
    var z = add64(vec2<u32>(keyer_seed(), 0u), vec2<u32>(0x7f4a7c15u, 0x9e3779b9u));
    z = add64(z, mul64(vec2<u32>(k, 0u), vec2<u32>(0x27d4eb4fu, 0xc2b2ae3du)));
    z = mul64(add64(z, vec2<u32>(draw, c)), vec2<u32>(0x1ce4e5b9u, 0xbf58476du));
    z = mul64(z ^ shr64(z, 27u), vec2<u32>(0x133111ebu, 0x94d049bbu));
    z = z ^ shr64(z, 31u);
    return f32(z.y >> 8u) / 16777216.0;
}

fn key(i: u32, x: i32, y: i32) {
    let c = src_colour(0u, x, y);
    let d = c - keyer_key();
    let t = clamp((sqrt(dot(d, d)) - keyer_tolerance()) / keyer_softness(), 0.0, 1.0);
    var a = t * t * (3.0 - 2.0 * t);
    let k = keyer_dominant();
    let others = max(c[(k + 1u) % 3u], c[(k + 2u) % 3u]);
    var out = c;
    if (c[k] > others) {
        out[k] = others + (c[k] - others) * a;
    }
    if (keyer_stack() == 1u) {
        let s = keyer_spill();
        let middle = 1.0 - abs(2.0 * a - 1.0);
        let cut = s * clamp((c[k] - others) / max(keyer_key()[k], 1e-6), 0.0, 1.0) * middle;
        a = clamp(a * (1.0 - cut), 0.0, 1.0);
        out = c * (1.0 - s) + out * s;
        tmp[i] = a;
    }
    put_rgb(i, out);
    put_alpha(i, a);
}

fn finish(i: u32) {
    let d = out_desc();
    let x = i32(i % d.w);
    let y = i32(i / d.w);
    var a = tmp[i];
    if (keyer_cleanup() > 0.0) {
        var sum = 0.0;
        for (var k = 0; k < 9; k++) {
            let u = clamp(x + k % 3 - 1, 0, i32(d.w) - 1);
            let v = clamp(y + k / 3 - 1, 0, i32(d.h) - 1);
            sum += tmp[u32(v) * d.w + u32(u)];
        }
        a = clamp(a - keyer_cleanup() * (a - sum / 9.0), 0.0, 1.0);
    }
    var c = get_rgb(i);
    if (a > 0.0 && a < 1.0) {
        c += (keyer_background() - c) * (keyer_wrap() * (1.0 - a));
    }
    if (keyer_grain() > 0.0 && a < 1.0) {
        for (var k = 0u; k < 3u; k++) {
            let g = uniform_of(i, k, 0u) + uniform_of(i, k, 1u) + uniform_of(i, k, 2u);
            c[k] += (g - 1.5) * 2.0 * (keyer_grain() * (1.0 - a));
        }
    }
    put_rgb(i, c);
    put_alpha(i, a);
}

fn body(i: u32, x: i32, y: i32) {
    if (keyer_pass() == 0u) {
        key(i, x, y);
    } else {
        finish(i);
    }
}
