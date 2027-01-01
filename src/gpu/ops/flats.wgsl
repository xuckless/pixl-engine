// Flattened paths (`document::Flat`) and `fill_coverage`. The op that includes
// this gives `flat_data(i)`, the words they are read from: each flat `n`,
// closed, its effective PathOp (0 Combine, 1 Join, 2 Subtract, 3 Intersect, 4
// Exclude), then n points.
fn flat_point(at: u32) -> vec2<f32> {
    return vec2<f32>(flat_data(at), flat_data(at + 1u));
}

// The distance to a segment, and how far along it (0..=1) the closest point is.
fn seg_near(p: vec2<f32>, a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    let d = b - a;
    let dd = d.x * d.x + d.y * d.y;
    var t = 0.0;
    if (dd > 0.0) {
        t = clamp(((p.x - a.x) * d.x + (p.y - a.y) * d.y) / dd, 0.0, 1.0);
    }
    return vec2<f32>(length(p - (a + t * d)), t);
}

fn seg_dist(p: vec2<f32>, a: vec2<f32>, b: vec2<f32>) -> f32 {
    return seg_near(p, a, b).x;
}

// A flat's points begin at `at`; `n` of them, the loop closing.
fn loop_dist(p: vec2<f32>, at: u32, n: u32) -> f32 {
    var m = 3.4e38;
    for (var i = 0u; i < n; i++) {
        m = min(m, seg_dist(p, flat_point(at + 2u * i), flat_point(at + 2u * ((i + 1u) % n))));
    }
    return m;
}

// Whether the segment crosses the ray from `p` towards +x.
fn crosses(p: vec2<f32>, a: vec2<f32>, b: vec2<f32>) -> bool {
    return (a.y > p.y) != (b.y > p.y) && a.x + (p.y - a.y) * (b.x - a.x) / (b.y - a.y) > p.x;
}

// What the segment adds to the winding number around `p`.
fn winds(p: vec2<f32>, a: vec2<f32>, b: vec2<f32>) -> i32 {
    let cross = (b.x - a.x) * (p.y - a.y) - (p.x - a.x) * (b.y - a.y);
    if (a.y <= p.y) {
        return select(0i, 1i, b.y > p.y && cross > 0.0);
    }
    return select(0i, -1i, b.y <= p.y && cross < 0.0);
}

fn loop_parity(p: vec2<f32>, at: u32, n: u32) -> bool {
    var inside = false;
    for (var i = 0u; i < n; i++) {
        if (crosses(p, flat_point(at + 2u * i), flat_point(at + 2u * ((i + 1u) % n)))) {
            inside = !inside;
        }
    }
    return inside;
}

fn loop_winding(p: vec2<f32>, at: u32, n: u32) -> i32 {
    var wn = 0;
    for (var i = 0u; i < n; i++) {
        wn += winds(p, flat_point(at + 2u * i), flat_point(at + 2u * ((i + 1u) % n)));
    }
    return wn;
}

fn fold(acc: f32, cov: f32, op: u32) -> f32 {
    switch op {
        case 2u: {
            return acc * (1.0 - cov);
        }
        case 3u: {
            return acc * cov;
        }
        case 4u: {
            return acc * (1.0 - cov) + cov * (1.0 - acc);
        }
        default: {
            return acc + cov - acc * cov;
        }
    }
}

// `fill_coverage`: each component (a flat not Join starts one) filled
// under the rule (0 non-zero, 1 even-odd), folded by its head's op. The
// `count` flats begin at `first`.
fn fill_cov(p: vec2<f32>, first: u32, count: u32, rule: u32, inverted: u32) -> f32 {
    var acc = 0.0;
    var at = first;
    var head = 0u;
    var inside = false;
    var winding = 0;
    var dmin = 3.4e38;
    var open = false;
    for (var f = 0u; f < count; f++) {
        let n = u32(flat_data(at));
        let op = u32(flat_data(at + 2u));
        if (open && op != 1u) {
            if (rule == 0u) {
                inside = winding != 0;
            }
            if (dmin < 3.4e38) {
                acc = fold(acc, clamp(0.5 - select(dmin, -dmin, inside), 0.0, 1.0), head);
            }
        }
        if (!open || op != 1u) {
            head = op;
            inside = false;
            winding = 0;
            dmin = 3.4e38;
            open = true;
        }
        let pts = at + 3u;
        if (n >= 2u) {
            dmin = min(dmin, loop_dist(p, pts, n));
            if (rule == 0u) {
                winding += loop_winding(p, pts, n);
            } else if (loop_parity(p, pts, n)) {
                inside = !inside;
            }
        }
        at = pts + 2u * n;
    }
    if (open) {
        if (rule == 0u) {
            inside = winding != 0;
        }
        if (dmin < 3.4e38) {
            acc = fold(acc, clamp(0.5 - select(dmin, -dmin, inside), 0.0, 1.0), head);
        }
    }
    return clamp(select(acc, 1.0 - acc, inverted == 1u), 0.0, 1.0);
}

