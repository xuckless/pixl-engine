// `MeshWarp`: the control offsets (fractions of the frame `frame` = x, y,
// w, h), bilinear at the pixel's place in the frame (`(x − frame.x) / dw`,
// dw = max(w − 1, 1)); the source point (pixel indices) is the pixel moved
// by the offset times the frame's size.
fn mesh_warp_axis(f: f32, n: u32) -> vec3<f32> {
    var g = 0.0;
    if (n > 1u) {
        g = clamp(f * f32(n - 1u), 0.0, f32(n - 1u));
    }
    let i0 = floor(g);
    return vec3<f32>(i0, min(i0 + 1.0, f32(n - 1u)), g - i0);
}

fn mesh_warp_at(x: f32, y: f32) -> vec2<f32> {
    let o = 2u * (u32(y) * mesh_warp_cols() + u32(x));
    return vec2<f32>(mesh_warp_offsets(o), mesh_warp_offsets(o + 1u));
}

fn map(x: i32, y: i32, c: u32) -> vec4<f32> {
    let d = mesh_warp_d();
    let ax = mesh_warp_axis(f32(x - i32(mesh_warp_frame(0u))) / d.x, mesh_warp_cols());
    let ay = mesh_warp_axis(f32(y - i32(mesh_warp_frame(1u))) / d.y, mesh_warp_rows());
    let c00 = mesh_warp_at(ax.x, ay.x);
    let c10 = mesh_warp_at(ax.y, ay.x);
    let c01 = mesh_warp_at(ax.x, ay.y);
    let c11 = mesh_warp_at(ax.y, ay.y);
    let top = c00 + (c10 - c00) * ax.z;
    let bot = c01 + (c11 - c01) * ax.z;
    let off = top + (bot - top) * ay.z;
    return vec4<f32>(f32(x) + off.x * mesh_warp_frame(2u), f32(y) + off.y * mesh_warp_frame(3u), 1.0, 1.0);
}

fn post_alpha(x: i32, y: i32, a: f32) -> f32 {
    return a;
}
