// The composite template (`Composite`'s eval): s = opacity · over's alpha ·
// the mask, then `source_over` (`over.wgsl`). Under is source 0 or (in place,
// `Sequence`, and a `Composite` on a picture) the output itself; over is
// source 1 or a solid colour; the mask is source 2 when bound.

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
        let frame = composite_frame();
        s = select(0.0, 1.0, dissolved(u32(x - i32(frame.x)), u32(y - i32(frame.y)), u32(frame.z)) < s);
    }
    let laid = source_over(cu, ab, cs, s, composite_mode(), composite_clamp_inputs(), composite_enter(), composite_leave());
    put_rgb(i, laid.xyz);
    put_alpha(i, laid.w);
}
