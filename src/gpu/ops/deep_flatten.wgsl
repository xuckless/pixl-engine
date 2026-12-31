// `DeepFlatten`: each sample's fragments composited farthest to nearest over
// the picture behind them (source 1, when bound), then the mean of a pixel's
// samples, premultiplied. Source 0 holds where each sample's fragments begin
// (and, one past the last, where they end), then the fragments, five words
// each: straight colour, alpha, blend. A blend is its mode, whether its inputs
// are held to 0..=1, and its moves in and out.
const DEEP_FRAGMENT: u32 = 5u;
const DEEP_BLEND: u32 = 38u;

// `c` through blend `at` with `behind` (straight).
fn deep_blend(at: u32, behind: vec3<f32>, c: vec3<f32>) -> vec3<f32> {
    let mode = p[at];
    if (mode == 0u || mode == 1u) {
        return c;
    }
    var a = move_through(behind, at + 2u);
    var b = move_through(c, at + 2u);
    if (p[at + 1u] == 1u) {
        a = clamp(a, vec3<f32>(0.0, 0.0, 0.0), vec3<f32>(1.0, 1.0, 1.0));
        b = clamp(b, vec3<f32>(0.0, 0.0, 0.0), vec3<f32>(1.0, 1.0, 1.0));
    }
    return move_through(blend_rgb(mode, a, b), at + 20u);
}

fn body(i: u32, x: i32, y: i32) {
    let each = deep_flatten_each();
    let first = each * p[0] + 1u;
    var under = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    if (src_desc(1u).bound == 1u) {
        let a = src_alpha(1u, x, y);
        under = vec4<f32>(src_rgb(1u, x, y) * a, a);
    }
    var sum = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    for (var s = 0u; s < each; s++) {
        let k = i * each + s;
        var over = under;
        for (var f = src0[k + 1u]; f > src0[k]; f--) {
            let at = first + DEEP_FRAGMENT * (f - 1u);
            var c = vec3<f32>(src_value(0u, at), src_value(0u, at + 1u), src_value(0u, at + 2u));
            let a = src_value(0u, at + 3u);
            let blend = src0[at + 4u];
            if (blend != 0u) {
                let straight = select(vec3<f32>(0.0, 0.0, 0.0), over.xyz / over.w, over.w > 0.0);
                let mixed = deep_blend(deep_flatten_blends_at() + DEEP_BLEND * blend, straight, c);
                c = c * (1.0 - over.w) + mixed * over.w;
            }
            over = vec4<f32>(c * a, a) + over * (1.0 - a);
        }
        sum += over / f32(each);
    }
    put_rgb(i, sum.xyz);
    put_alpha(i, sum.w);
}
