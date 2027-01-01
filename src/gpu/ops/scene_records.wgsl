// The record of every triangle of the card's meshes, a thread each, written
// into the view's buffer after its words: what `raster::device_view` writes for
// a listed one (`SCENE_TRIANGLE` words, whole, its surface in the scene's
// table), then its screen corners. `src0` is the meshes, `src1` the view's
// table of draws, `src2` the projected vertices. Bit 2 of the flags: not drawn
// (its draw is the CPU's here or unseen, its area is none, or its back is
// turned to a `Faces::Front` draw), as `raster::triangles` leaves it out.

const SCENE_INDEX: u32 = 5u;
const SCENE_DRAW: u32 = 50u;
const SCENE_POINT: u32 = 9u;
const SCENE_CARD_RECORD: u32 = 31u;

fn scene_point(i: u32) -> vec2<f32> {
    return vec2<f32>(bitcast<f32>(src2[i]), bitcast<f32>(src2[i + 1u]));
}

fn body(n: u32, _x: i32, _y: i32) {
    let m = scene_records_indices() + SCENE_INDEX * n;
    let t = SCENE_DRAW * src0[m + 3u];
    let draw = src1[t];
    let out = scene_records_records() + SCENE_CARD_RECORD * n;
    if ((draw & 1u) == 0u) {
        dst[out + 1u] = bitcast<f32>(4u);
        return;
    }
    let at = vec3<u32>(src0[m], src0[m + 1u], src0[m + 2u]) * SCENE_POINT;
    var x: array<vec2<f32>, 3>;
    var y: array<vec2<f32>, 3>;
    var depth: array<vec2<f32>, 3>;
    var w: array<vec2<f32>, 3>;
    for (var c = 0u; c < 3u; c++) {
        x[c] = scene_point(at[c]);
        y[c] = scene_point(at[c] + 2u);
        depth[c] = scene_point(at[c] + 4u);
        if (scene_records_perspective() == 1u) {
            w[c] = depth[c];
        } else {
            w[c] = vec2<f32>(1.0, 0.0);
        }
    }
    // Twice the signed screen area; screen y runs down, so the back is positive.
    let area = ds_add(
        ds_mul(ds_add(x[1], -x[0]), ds_add(y[2], -y[0])),
        -ds_mul(ds_add(x[2], -x[0]), ds_add(y[1], -y[0])),
    ).x;
    let back = area > 0.0;
    if (!(area > 0.0 || area < 0.0) || (back && (draw & 2u) != 0u)) {
        dst[out + 1u] = bitcast<f32>(4u);
        return;
    }
    // The weights are a ratio: 1 / w over the greatest of them.
    var least = w[0];
    for (var c = 1u; c < 3u; c++) {
        if (w[c].x < least.x) {
            least = w[c];
        }
    }
    let number = src0[m + 4u];
    dst[out] = bitcast<f32>(src1[t + 1u]);
    dst[out + 1u] = bitcast<f32>(u32(back));
    for (var c = 0u; c < 3u; c++) {
        dst[out + 2u + c] = ds_div(least, w[c]).x;
        dst[out + 5u + c] = depth[c].x;
        for (var k = 0u; k < 3u; k++) {
            dst[out + 8u + 3u * c + k] = bitcast<f32>(src2[at[c] + 6u + k]);
        }
        let corner = out + 19u + 4u * c;
        dst[corner] = x[c].x;
        dst[corner + 1u] = x[c].y;
        dst[corner + 2u] = y[c].x;
        dst[corner + 3u] = y[c].y;
    }
    // 21 words of normals and texture points a triangle in the scene's table.
    dst[out + 17u] = bitcast<f32>(21u * number);
    dst[out + 18u] = bitcast<f32>(number);
}
