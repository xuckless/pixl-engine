// The texels of a shadow map outside the tiles its kernel takes
// (`raster::covered`), which no caster reaches: `empty`, a thread a texel. The
// map is `size` × `size` from word `first` of the scratch, the rectangle left
// out from (`x0`, `y0`) to (`x1`, `y1`): first the rows above it, then what
// lies left and right of it, then the rows below.
fn body(t: u32, _x: i32, _y: i32) {
    let size = scene_fill_size();
    let left = scene_fill_x0();
    let wide = scene_fill_x1() - left;
    let above = scene_fill_y0() * size;
    let beside = size - wide;
    let middle = beside * (scene_fill_y1() - scene_fill_y0());
    var at = t;
    if (t >= above) {
        let u = t - above;
        if (u < middle) {
            var x = u % beside;
            if (x >= left) {
                x += wide;
            }
            at = above + u / beside * size + x;
        } else {
            at = scene_fill_y1() * size + (u - middle);
        }
    }
    tmp[scene_fill_first() + at] = scene_fill_empty();
}
