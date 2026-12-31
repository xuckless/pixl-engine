
// `bands::cell_means`: a pixel of dst the mean of each colour's photosites
// in its `k` x `k` cell of the mosaic (src0), the kept frame's first cell
// at (x0, y0).
fn kernel(i: u32) {
    let d = out_desc();
    let k = i32(raw_cells_k());
    let x0 = i32(raw_cells_x0()) + (d.x + i32(i % d.w)) * k;
    let y0 = i32(raw_cells_y0()) + (d.y + i32(i / d.w)) * k;
    var sum = vec3<f32>(0.0, 0.0, 0.0);
    var n = vec3<f32>(0.0, 0.0, 0.0);
    for (var y = y0; y < y0 + k; y++) {
        for (var x = x0; x < x0 + k; x++) {
            let c = colour(y, x);
            sum[c] += photosite(y, x);
            n[c] += 1.0;
        }
    }
    put_rgb(i, sum / max(n, vec3<f32>(1.0, 1.0, 1.0)));
}
