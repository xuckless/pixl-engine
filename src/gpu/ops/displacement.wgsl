// `Displacement`: the map (source 1) read nearest by the pixel's place in
// the frame (`map_index`), its R and G held to 0..=1 (grey: both its one
// channel), the pixel moved by `(v − 0.5)·scale`; pixel indices.
fn displacement_index(local: i32, frame_len: f32, map_len: f32, map_start: f32) -> i32 {
    let m = i32((f32(local) + 0.5) / frame_len * map_len);
    return i32(map_start) + min(m, i32(map_len) - 1);
}

fn map(x: i32, y: i32, c: u32) -> vec4<f32> {
    let mx = displacement_index(x - i32(displacement_frame(0u)), displacement_frame(2u), displacement_map(2u), displacement_map(0u));
    let my = displacement_index(y - i32(displacement_frame(1u)), displacement_frame(3u), displacement_map(3u), displacement_map(1u));
    let r = src_sample(1u, mx, my, 0u);
    var g = r;
    if (src_desc(1u).ch == 3u) {
        g = src_sample(1u, mx, my, 1u);
    }
    let s = displacement_scale();
    return vec4<f32>(f32(x) + (clamp(r, 0.0, 1.0) - 0.5) * s, f32(y) + (clamp(g, 0.0, 1.0) - 0.5) * s, 1.0, 1.0);
}

fn post_alpha(x: i32, y: i32, a: f32) -> f32 {
    return a;
}
