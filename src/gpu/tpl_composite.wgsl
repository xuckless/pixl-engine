
// The composite template (`Composite`'s eval): s = opacity · over's alpha ·
// the mask; αout = s + αb(1 − s); C = (s(1 − αb)·Cs + s·αb·B + (1 − s)·αb·Cu)
// / αout, B the blend of under and over in the blend's space (an analytic
// move in, the formula, the move out; inputs clamped to 0..=1 for a
// display-range mode in an encoded space). Under is source 0 or (in place,
// `Sequence`, and a `Composite` on a picture) the output itself; over is source 1 or a solid colour; the
// mask is source 2 when bound. Where s ≤ 0 under is kept, alpha and all.
// `Dissolve`'s fraction of the pixel's place in the frame (`dissolve_fraction`).
fn dissolved(x: i32, y: i32) -> f32 {
    let frame = composite_frame();
    let px = vec2<u32>(u32(x - i32(frame.x)), u32(y - i32(frame.y)));
    let at = add64(mul_wide(px.y, u32(frame.z)), vec2<u32>(px.x, 0u));
    let z = mix64(add64(at, vec2<u32>(0x7f4a7c15u, 0x9e3779b9u)));
    return f32(z.y >> 8u) / 16777216.0;
}

fn clamped(c: vec3<f32>) -> vec3<f32> {
    if (composite_clamp_inputs() == 1u) {
        return clamp(c, vec3<f32>(0.0, 0.0, 0.0), vec3<f32>(1.0, 1.0, 1.0));
    }
    return c;
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let t = thread_index(gid, groups);
    if (t >= p[0]) {
        return;
    }
    let d = out_desc();
    // A thread a pixel of the area laid on; `i` is then its place in the output.
    let area = composite_area();
    let x = i32(area.x) + i32(t % u32(area.z));
    let y = i32(area.y) + i32(t / u32(area.z));
    let i = u32(y - d.y) * d.w + u32(x - d.x);
    var cu = vec3<f32>(0.0, 0.0, 0.0);
    var ab = 0.0;
    if (composite_under_in_place() == 1u) {
        cu = get_rgb(i);
        ab = get_alpha(i);
    } else if (src_desc(0u).bound == 1u) {
        cu = src_rgb(0u, x, y);
        ab = src_alpha(0u, x, y);
    }
    var cs = composite_over_rgb();
    var s = composite_opacity();
    if (composite_over_solid() == 0u) {
        cs = src_rgb(1u, x, y);
        s = s * src_alpha(1u, x, y);
    }
    if (src_desc(2u).bound == 1u) {
        s = s * src_sample(2u, x, y, 0u);
    }
    if (composite_dissolve() == 1u && s > 0.0 && s < 1.0) {
        s = select(0.0, 1.0, dissolved(x, y) < s);
    }
    if (s <= 0.0) {
        put_rgb(i, cu);
        put_alpha(i, ab);
        return;
    }
    let a_out = s + ab * (1.0 - s);
    put_alpha(i, a_out);
    if (a_out <= 0.0) {
        put_rgb(i, cu);
        return;
    }
    var b = cs;
    let mode = composite_mode();
    if (mode != 0u && mode != 1u) {
        let into = composite_enter();
        b = move_through(blend_rgb(mode, clamped(move_through(cu, into)), clamped(move_through(cs, into))), composite_leave());
    }
    put_rgb(i, (s * (1.0 - ab) * cs + s * ab * b + (1.0 - s) * ab * cu) / a_out);
}
