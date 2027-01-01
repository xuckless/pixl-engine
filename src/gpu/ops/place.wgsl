// `Place`: the gather's map is its placement (`plane_map.wgsl`).
fn map(x: i32, y: i32, c: u32) -> vec4<f32> {
    return place_at(PlaneMap(place_inv(0u), place_inv(1u), place_inv(2u), place_depth(), place_clip_on(), place_clip()), x, y);
}

fn post_alpha(x: i32, y: i32, a: f32) -> f32 {
    return a;
}
