// `hdr::headroom_plane` of the image moved into Rec.2020 nits: per pixel
// `min(log2(Y / white) / stops, 1)` above white, 0 at and below it (a grey
// image's one sample is its luminance).
fn body(i: u32, x: i32, y: i32) {
    let d = src_desc(0u);
    var c = src_rgb(0u, x, y);
    var l = c.x * headroom_plane_white();
    if (d.ch == 3u) {
        c = vec3<f32>(dot3(headroom_plane_to_2020(0u), c), dot3(headroom_plane_to_2020(1u), c), dot3(headroom_plane_to_2020(2u), c)) * headroom_plane_white();
        let w = headroom_plane_luma();
        l = w.x * c.x + w.y * c.y + w.z * c.z;
    }
    var v = 0.0;
    if (l > headroom_plane_white()) {
        v = min(log2(l / headroom_plane_white()) / headroom_plane_stops(), 1.0);
    }
    put(i, 0u, v);
}

// A row times a colour, summed left to right (`hdr::apply_matrix`).
fn dot3(r: vec3<f32>, c: vec3<f32>) -> f32 {
    return r.x * c.x + r.y * c.y + r.z * c.z;
}
