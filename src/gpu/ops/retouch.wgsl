// `retouch::run_step`'s clone, red eye and pet eye: `in + w (r − in)` in the
// step's space, `r` itself at full weight. A clone at full weight is the
// source's own sample, moved through no space; a pixel whose bits the blend
// leaves alone is left alone.
fn body(i: u32, x: i32, y: i32) {
    let was = src_rgb(0u, x, y);
    let w = src_sample(1u, x, y, 0u);
    if (w <= 0.0) {
        put_rgb(i, was);
        return;
    }
    let there = src_rgb(0u, x + retouch_dx(), y + retouch_dy());
    if (retouch_toward() == 0u && w >= 1.0) {
        put_rgb(i, there);
        return;
    }
    let a = move_through(was, retouch_enter());
    var r = a;
    switch retouch_toward() {
        case 0u: {
            r = move_through(there, retouch_enter());
        }
        case 1u: {
            let held = min(a.x, (a.y + a.z) / 2.0);
            r.x = a.x + retouch_desaturate() * (held - a.x);
            r *= 1.0 - retouch_darken();
        }
        default: {
            let level = src_sample(2u, x, y, 0u);
            r = vec3<f32>(level, level, level);
        }
    }
    let v = select(a + w * (r - a), r, w >= 1.0);
    if (all(bitcast<vec3<u32>>(v) == bitcast<vec3<u32>>(a))) {
        put_rgb(i, was);
        return;
    }
    put_rgb(i, move_through(v, retouch_leave()));
}
