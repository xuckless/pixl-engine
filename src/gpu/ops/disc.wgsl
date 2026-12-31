// `mask_raster::shift`: the maximum over flat discs, a disc's rows two reads
// each of a table of maxima over 2^level samples from each column. The table
// is made a level at a time (`pad` columns of nothing on its left, for the
// windows that start past the edge), and the rows whose span that level
// covers are folded into the scratch (radius n's plane, then n + 1's). A
// minimum is the maximum of the negated plane.
// pass 0 the table's first level and the scratch; 1 the next level from the
// last; 2 the rows lo..hi from the centre of the disc `rho`; 3 the blend.
const NOTHING: f32 = -3.4e38;

fn table(x: i32, y: i32) -> f32 {
    return src_value(0u, u32(y * (disc_w() + disc_pad()) + x + disc_pad()));
}

fn half_width(d: i32) -> i32 {
    let left = disc_rho() * disc_rho() - d * d;
    var i = i32(sqrt(f32(left)));
    while (i * i > left) {
        i -= 1;
    }
    while ((i + 1) * (i + 1) <= left) {
        i += 1;
    }
    return i;
}

fn body(i: u32, _x: i32, _y: i32) {
    let w = disc_w();
    let n = u32(w * disc_h());
    switch disc_pass() {
        case 0u: {
            let wide = w + disc_pad();
            let x = i32(i) % wide - disc_pad();
            var v = NOTHING;
            if (x >= 0) {
                v = disc_sign() * src_value(0u, u32(i32(i) / wide * w + x));
            }
            put(i, 0u, v);
            if (i < n) {
                tmp[i] = NOTHING;
                tmp[n + i] = NOTHING;
            }
        }
        case 1u: {
            let wide = w + disc_pad();
            let x = i32(i) % wide;
            let half = 1 << (disc_level() - 1u);
            var v = src_value(0u, i);
            if (x + half < wide) {
                v = max(v, src_value(0u, i + u32(half)));
            }
            put(i, 0u, v);
        }
        case 2u: {
            let x = i32(i) % w;
            let y = i32(i) / w;
            let at = disc_which() * n + i;
            var v = tmp[at];
            for (var d = disc_lo(); d < disc_hi(); d++) {
                let hw = half_width(d);
                let end = x + hw + 1 - (1 << disc_level());
                if (y - d >= 0) {
                    v = max(v, max(table(x - hw, y - d), table(end, y - d)));
                }
                if (y + d < disc_h()) {
                    v = max(v, max(table(x - hw, y + d), table(end, y + d)));
                }
            }
            tmp[at] = v;
        }
        default: {
            var v = tmp[i];
            if (disc_blend() > 0.0) {
                v += disc_blend() * (tmp[n + i] - v);
            }
            put(i, 0u, disc_sign() * v);
        }
    }
}
