// A layer's or a masked group's result over what it was given
// (`grade_run::composite`): w = opacity · the mask, out = under + w ·
// (blend(under, over) − under), the blend in its own space. A pixel whose w is
// 0 keeps what it had, one whose w is 1 takes the result; a channel the result
// left alone stays as it was. Under is source 0 or (in place) the output; over
// is source 1; the mask is source 2 when bound. Under's alpha is kept.
// `dissolve` 1 makes w the pixel's own choice, by its place in the frame.
fn dissolved(x: i32, y: i32) -> f32 {
    let frame = layer_mix_frame();
    let px = vec2<u32>(u32(x - i32(frame.x)), u32(y - i32(frame.y)));
    let at = add64(mul_wide(px.y, u32(frame.z)), vec2<u32>(px.x, 0u));
    let z = mix64(add64(at, vec2<u32>(0x7f4a7c15u, 0x9e3779b9u)));
    return f32(z.y >> 8u) / 16777216.0;
}

fn clamped(c: vec3<f32>) -> vec3<f32> {
    if (layer_mix_clamp_inputs() == 1u) {
        return clamp(c, vec3<f32>(0.0, 0.0, 0.0), vec3<f32>(1.0, 1.0, 1.0));
    }
    return c;
}

fn body(i: u32, x: i32, y: i32) {
    let in_place = layer_mix_under_in_place() == 1u;
    var under = vec3<f32>(0.0, 0.0, 0.0);
    if (in_place) {
        under = get_rgb(i);
    } else {
        under = src_rgb(0u, x, y);
        put_alpha(i, src_alpha(0u, x, y));
    }
    var w = layer_mix_opacity();
    if (src_desc(2u).bound == 1u) {
        w = w * src_sample(2u, x, y, 0u);
    }
    if (layer_mix_dissolve() == 1u && w > 0.0 && w < 1.0) {
        w = select(0.0, 1.0, dissolved(x, y) < w);
    }
    if (w <= 0.0) {
        put_rgb(i, under);
        return;
    }
    var over = src_rgb(1u, x, y);
    let mode = layer_mix_mode();
    if (mode > 1u) {
        let into = layer_mix_enter();
        over = move_through(blend_rgb(mode, clamped(move_through(under, into)), clamped(move_through(over, into))), layer_mix_leave());
    }
    if (w >= 1.0) {
        put_rgb(i, over);
        return;
    }
    put_rgb(i, select(under + w * (over - under), under, over == under));
}
