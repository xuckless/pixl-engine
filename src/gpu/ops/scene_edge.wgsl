// `raster::Edge`'s, from corner `a` to corner `b` (each x then y, a
// double-single each, from the view rectangle's corner) of a triangle whose
// side is `s`: its value at the tile's corner `q`, then its slopes, x and y.
// A tile list's entry (`scene_expand`) and a triangle of the card's (`scene`)
// are made by this one, so they decide a sample alike.
fn scene_edge(a: vec4<f32>, b: vec4<f32>, q: vec2<f32>, s: f32) -> vec3<f32> {
    let x = ds_add(b.zw, -a.zw) * -s;
    let y = ds_add(b.xy, -a.xy) * s;
    let dx = ds_add(vec2<f32>(q.x, 0.0), -a.xy);
    let dy = ds_add(vec2<f32>(q.y, 0.0), -a.zw);
    return vec3<f32>(ds_add(ds_mul(y, dy), ds_mul(x, dx)).x, x.x, y.x);
}
