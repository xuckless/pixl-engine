// The picture read in a mask's space (`mask_run::read_in_space`): what 0 the
// key's weight (`grade_run::key_weight`), 1 the space's luma, 2 its colour,
// a grey value three times. Nothing (0) outside the picture. The bands are
// hue, saturation and luma: on, centre, width, softness.

fn body(i: u32, x: i32, y: i32) {
    let d = src_desc(0u);
    let here = inside(d, x, y);
    var c = vec3<f32>(0.0, 0.0, 0.0);
    if (here) {
        c = move_through(src_rgb(0u, x, y), keyed_move());
    }
    switch keyed_what() {
        case 0u: {
            var w = 0.0;
            if (here) {
                w = key_weight(c, d.ch == 3u, dot(keyed_luma(), c), keyed_bands_at());
            }
            put(i, 0u, w);
        }
        case 1u: {
            put(i, 0u, select(c.x, dot(keyed_luma(), c), d.ch == 3u));
        }
        default: {
            put_rgb(i, select(c.xxx, c, d.ch == 3u));
        }
    }
}
