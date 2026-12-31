// `Liquify` (`document::liquify_displacement`): each dab (centre, radius,
// push; five words, in order) adds `push · s(1 − |p − c| / r)` inside its
// radius, s the smoothstep; the sum is held to the content box's diagonal;
// the source point is p less it.
fn map(x: i32, y: i32, c: u32) -> vec4<f32> {
    let p = vec2<f32>(f32(x) + 0.5, f32(y) + 0.5);
    var acc = vec2<f32>(0.0, 0.0);
    for (var k = 0u; k < liquify_count(); k++) {
        let o = 5u * k;
        let centre = vec2<f32>(liquify_dabs(o), liquify_dabs(o + 1u));
        let r = liquify_dabs(o + 2u);
        let dist = length(p - centre);
        if (dist >= r) {
            continue;
        }
        let u = clamp(1.0 - dist / r, 0.0, 1.0);
        let influence = u * u * (3.0 - 2.0 * u);
        acc += vec2<f32>(liquify_dabs(o + 3u), liquify_dabs(o + 4u)) * influence;
    }
    let mag = length(acc);
    let diag = liquify_diag();
    if (mag > diag && mag > 0.0) {
        acc = acc * (diag / mag);
    }
    return vec4<f32>(p - acc, 1.0, 1.0);
}

fn post_alpha(x: i32, y: i32, a: f32) -> f32 {
    return a;
}
