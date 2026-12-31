// lut.rs's `apply_1d` and `apply_3d` (wave 3, group 2): the table in the
// step's words, red fastest; `locate` and `locate_extended` as there; a
// cube's tetrahedral path chosen by the same comparisons. What the CPU
// counts as beyond (a pixel scaled under ScaleHeadroom, a sample carried
// under ExtendSlope) is counted into `bad[counter]`.

// `locate` (extend 0) or `locate_extended` (extend 1) on `axis`: the lower
// index, the fraction, and 1 where the value was outside the domain.
fn lut_locate(v: f32, axis: u32) -> vec3<f32> {
    let min = lut_min()[axis];
    let inv = lut_inv()[axis];
    let size = lut_size();
    let top = f32(size - 1u);
    if (lut_ood() == 2u) {
        let t = clamp((v - min) * inv, -lut_extend_limit(), lut_extend_limit());
        if (t < 0.0) {
            return vec3<f32>(0.0, t * top, 1.0);
        }
        if (t > 1.0) {
            let q = t * top;
            return vec3<f32>(f32(size - 2u), q - f32(size - 2u), 1.0);
        }
    }
    var t = (v - min) * inv;
    var outside = 0.0;
    if (t < 0.0) {
        t = 0.0;
        outside = 1.0;
    } else if (t > 1.0) {
        t = 1.0;
        outside = 1.0;
    }
    let q = t * top;
    let i = u32(q);
    if (i >= size - 1u) {
        return vec3<f32>(f32(size - 2u), 1.0, outside);
    }
    return vec3<f32>(f32(i), q - f32(i), outside);
}

fn lut_entry(k: u32) -> vec3<f32> {
    return vec3<f32>(lut_table(k), lut_table(k + 1u), lut_table(k + 2u));
}

fn lut(i: u32) {
    let c = pixel;
    var m = 1.0;
    if (lut_ood() == 1u) {
        let s = lut_scale();
        m = max(max(max(m, c.x * s.x), c.y * s.y), c.z * s.z);
    }
    var at = c;
    if (m > 1.0) {
        atomicAdd(&bad[tally + lut_counter()], 1u);
        at = c / m;
    }
    let lr = lut_locate(at.x, 0u);
    let lg = lut_locate(at.y, 1u);
    let lb = lut_locate(at.z, 2u);
    if (lut_ood() == 2u) {
        let carried = u32(lr.z + lg.z + lb.z);
        if (carried > 0u) {
            atomicAdd(&bad[tally + lut_counter()], carried);
        }
    }
    var v: vec3<f32>;
    if (lut_kind() == 0u) {
        let lo = vec3<f32>(lut_table(u32(lr.x) * 3u), lut_table(u32(lg.x) * 3u + 1u), lut_table(u32(lb.x) * 3u + 2u));
        let hi = vec3<f32>(lut_table(u32(lr.x) * 3u + 3u), lut_table(u32(lg.x) * 3u + 4u), lut_table(u32(lb.x) * 3u + 5u));
        v = lo + vec3<f32>(lr.y, lg.y, lb.y) * (hi - lo);
    } else {
        let size = lut_size();
        let off_r = 3u;
        let off_g = 3u * size;
        let off_b = 3u * size * size;
        let base = u32(lr.x) * off_r + u32(lg.x) * off_g + u32(lb.x) * off_b;
        let dr = lr.y;
        let dg = lg.y;
        let db = lb.y;
        var a: u32;
        var b: u32;
        var w = vec3<f32>(0.0, 0.0, 0.0);
        if (dr > dg) {
            if (dg > db) {
                a = off_r;
                b = off_r + off_g;
                w = vec3<f32>(dr, dg, db);
            } else if (dr > db) {
                a = off_r;
                b = off_r + off_b;
                w = vec3<f32>(dr, db, dg);
            } else {
                a = off_b;
                b = off_r + off_b;
                w = vec3<f32>(db, dr, dg);
            }
        } else if (db > dg) {
            a = off_b;
            b = off_g + off_b;
            w = vec3<f32>(db, dg, dr);
        } else if (db > dr) {
            a = off_g;
            b = off_g + off_b;
            w = vec3<f32>(dg, db, dr);
        } else {
            a = off_g;
            b = off_r + off_g;
            w = vec3<f32>(dg, dr, db);
        }
        let c000 = lut_entry(base);
        let ca = lut_entry(base + a);
        let cb = lut_entry(base + b);
        let c111 = lut_entry(base + off_r + off_g + off_b);
        v = c000 + w.x * (ca - c000) + w.y * (cb - ca) + w.z * (c111 - cb);
    }
    if (m > 1.0) {
        v = v * m;
    }
    pixel = c + lut_amount() * (v - c);
}
