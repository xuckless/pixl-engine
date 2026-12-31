
// The pointwise template: one thread per output pixel, `body(i, x, y)` with
// the pixel's index in the output and its canvas coordinates.
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let i = thread_index(gid, groups);
    if (i >= p[0]) {
        return;
    }
    let d = out_desc();
    body(i, d.x + i32(i % d.w), d.y + i32(i / d.w));
}
