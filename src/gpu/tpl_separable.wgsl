
// The separable template, over the output's rectangle (one sample a
// pixel): `pass_x` sums each row's taps from source 0 (or, when the body's
// `from_output()` is 1, the output) into the scratch; `pass_y` sums each
// column's from the scratch into the output, through `finish` on the last
// pass. Taps outside the rectangle are left out; the body's `weight(j)`
// weighs offset j in -reach()..=reach(), and `norm(i, len, axis)` scales
// the sum at position i of a line of len (axis 0 across, 1 down).
fn read_x(k: u32) -> f32 {
    if (from_output() == 1u) {
        return dst[k];
    }
    return src_value(0u, k);
}

@compute @workgroup_size(256)
fn pass_x(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let i = thread_index(gid, groups);
    if (i >= p[0]) {
        return;
    }
    let d = out_desc();
    let x = i32(i % d.w);
    let row = i - u32(x);
    let r = reach();
    var acc = 0.0;
    for (var j = -r; j <= r; j++) {
        let t = x + j;
        if (t >= 0 && t < i32(d.w)) {
            acc += weight(j) * read_x(row + u32(t));
        }
    }
    tmp[i] = acc * norm(x, i32(d.w), 0u);
}

@compute @workgroup_size(256)
fn pass_y(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let t = thread_index(gid, groups);
    let d = out_desc();
    let at = block_pixel(t, d.w, vec2<u32>(32u, 8u));
    if (t >= p[0] || at.x >= d.w || at.y >= d.h) {
        return;
    }
    let i = at.y * d.w + at.x;
    let x = at.x;
    let y = i32(at.y);
    let r = reach();
    var acc = 0.0;
    for (var j = -r; j <= r; j++) {
        let t = y + j;
        if (t >= 0 && t < i32(d.h)) {
            acc += weight(j) * tmp[u32(t) * d.w + x];
        }
    }
    dst[i] = finish(acc * norm(y, i32(d.h), 1u));
}
