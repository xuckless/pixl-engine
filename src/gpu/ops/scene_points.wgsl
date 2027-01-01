// `raster::triangles`' projection for the card's meshes, a thread a vertex,
// in double-single: the projected point is the CPU's to about 2^-45. `src0` is
// the meshes (`raster::DeviceMeshes`), `src1` the view's table of draws
// (`raster::DeviceCard::table`). A vertex of a draw the card does not draw
// here is left as it is: no record reads it.

const SCENE_VERTEX: u32 = 4u;
const SCENE_DRAW: u32 = 50u;
const SCENE_POINT: u32 = 9u;

fn scene_table(i: u32) -> vec2<f32> {
    return vec2<f32>(bitcast<f32>(src1[i]), bitcast<f32>(src1[i + 1u]));
}

// Row `r` of the matrix whose twelve double-singles begin at `at`, on `p`.
fn scene_row(at: u32, r: u32, p: vec3<f32>) -> vec2<f32> {
    let m = at + 8u * r;
    var sum = scene_table(m + 6u);
    for (var c = 0u; c < 3u; c++) {
        sum = ds_add(sum, ds_mul(scene_table(m + 2u * c), vec2<f32>(p[c], 0.0)));
    }
    return sum;
}

fn body(i: u32, _x: i32, _y: i32) {
    let v = SCENE_VERTEX * i;
    let p = vec3<f32>(bitcast<f32>(src0[v]), bitcast<f32>(src0[v + 1u]), bitcast<f32>(src0[v + 2u]));
    let t = SCENE_DRAW * src0[v + 3u];
    if ((src1[t] & 1u) == 0u) {
        return;
    }
    let depth = -scene_row(t + 2u, 2u, p);
    var x = ds_mul(scene_points_k(), scene_row(t + 2u, 0u, p));
    var y = ds_mul(scene_points_k(), scene_row(t + 2u, 1u, p));
    if (scene_points_perspective() == 1u) {
        x = ds_div(x, depth);
        y = ds_div(y, depth);
    }
    // Screen y runs down.
    x = ds_add(scene_points_x(), x);
    y = ds_add(scene_points_y(), -y);
    let o = SCENE_POINT * i;
    dst[o] = x.x;
    dst[o + 1u] = x.y;
    dst[o + 2u] = y.x;
    dst[o + 3u] = y.y;
    dst[o + 4u] = depth.x;
    dst[o + 5u] = depth.y;
    for (var r = 0u; r < 3u; r++) {
        dst[o + 6u + r] = scene_row(t + 26u, r, p).x;
    }
}
