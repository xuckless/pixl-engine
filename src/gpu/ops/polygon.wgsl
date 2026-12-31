
// mask_raster's `rasterise_pixels` for one pixel: over SUBSAMPLES (16)
// sub-scanlines, the winding at the pixel's left edge from the crossings
// before it, then the crossings inside it walked in x order (ties by edge
// index), each span added with `add_span`'s three formulas (a span that
// began left of the pixel adds `w` or `(xb − x)·w`, one that begins inside
// `((x + 1) − xa)·w` or `(xb − xa)·w`), xb held to the frame's width; a
// sub-scanline with fewer than two crossings adds nothing.
fn polygon_inside(winding: i32) -> bool {
    if (polygon_rule() == 0u) {
        return winding != 0;
    }
    return winding % 2 != 0;
}

fn polygon_step(dir: f32) -> i32 {
    return select(1, i32(dir), polygon_rule() == 0u);
}

fn body(i: u32, x: i32, y: i32) {
    let o = polygon_frame_origin();
    let fx = f32(x) - o.x;
    let fy = f32(y) - o.y;
    let n = polygon_count();
    let at = polygon_edges_at();
    let fw = polygon_frame_width();
    let w = 1.0 / 16.0;
    var cov = 0.0;
    for (var k = 0u; k < 16u; k++) {
        let ys = fy + (f32(k) + 0.5) * w;
        var total = 0u;
        var winding = 0;
        for (var e = 0u; e < n; e++) {
            let b = at + 5u * e;
            if (word(b) <= ys && ys < word(b + 1u)) {
                total += 1u;
                let cx = word(b + 2u) + (ys - word(b)) * word(b + 3u);
                if (cx < fx) {
                    winding += polygon_step(word(b + 4u));
                }
            }
        }
        if (total < 2u) {
            continue;
        }
        var inside = polygon_inside(winding);
        var began = inside;
        var start = fx;
        var last_x = fx;
        var last_e = -1;
        loop {
            var next_x = fx + 1.0;
            var next_e = -1;
            var next_dir = 0.0;
            for (var e = 0u; e < n; e++) {
                let b = at + 5u * e;
                if (word(b) <= ys && ys < word(b + 1u)) {
                    let cx = word(b + 2u) + (ys - word(b)) * word(b + 3u);
                    let later = cx > last_x || (cx == last_x && i32(e) > last_e);
                    let sooner = cx < next_x || (cx == next_x && next_e >= 0 && i32(e) < next_e);
                    if (cx >= fx && later && sooner) {
                        next_x = cx;
                        next_e = i32(e);
                        next_dir = word(b + 4u);
                    }
                }
            }
            if (next_e < 0) {
                break;
            }
            winding += polygon_step(next_dir);
            let now = polygon_inside(winding);
            if (now && !inside) {
                start = next_x;
                began = false;
            } else if (!now && inside) {
                let xb = min(next_x, fw);
                cov += select((xb - start) * w, (xb - fx) * w, began);
            }
            inside = now;
            last_x = next_x;
            last_e = next_e;
        }
        if (inside) {
            cov += select(((fx + 1.0) - start) * w, w, began);
        }
    }
    put(i, 0u, clamp(cov, 0.0, 1.0));
}
