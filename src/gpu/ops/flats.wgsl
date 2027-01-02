// Flattened paths (`document::Flat`) and `fill_coverage`. The op that includes
// this gives `flat_data(i)`, the words they are read from: each flat `n`,
// closed, its effective PathOp (0 Combine, 1 Join, 2 Subtract, 3 Intersect, 4
// Exclude), then n points.

// A winding averaged over a pixel is summed in whole numbers, this many to one,
// so that segments which cancel do so exactly (`document::winding_units`; the
// device's holds 2047 turns).
const WINDING_ONE: i32 = 1048576;
// `document::LEAST_COVER`: 1/65536.
const LEAST_COVER: f32 = 0.0000152587890625;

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

// Whether the segment crosses the ray from `p` towards +x.
fn crosses(p: vec2<f32>, a: vec2<f32>, b: vec2<f32>) -> bool {
    return (a.y > p.y) != (b.y > p.y) && a.x + (p.y - a.y) * (b.x - a.x) / (b.y - a.y) > p.x;
}

fn winding_units(v: f32) -> i32 {
    return i32(round(v * f32(WINDING_ONE)));
}

// `document::row_share`: how far down the rows of the pixel of half sides `pix`
// round `p` the height `y` lies.
fn row_share(p: vec2<f32>, pix: vec2<f32>, y: f32) -> f32 {
    return clamp((y - (p.y - pix.y)) / (2.0 * pix.y), 0.0, 1.0);
}

// `document::winding_area`: the rows of the pixel the segment crosses, each for
// the share of the pixel to its left.
fn winding_area(p: vec2<f32>, pix: vec2<f32>, a: vec2<f32>, b: vec2<f32>) -> i32 {
    let first = row_share(p, pix, a.y);
    let last = row_share(p, pix, b.y);
    if (first == last) {
        return 0;
    }
    let ys = vec2<f32>(p.y - pix.y) + vec2<f32>(first, last) * (2.0 * pix.y);
    let t = clamp((ys - vec2<f32>(a.y)) / (b.y - a.y), vec2<f32>(0.0), vec2<f32>(1.0));
    let u = (vec2<f32>(a.x) + t * (b.x - a.x) - vec2<f32>(p.x - pix.x)) / (2.0 * pix.x);
    let lo = min(u.x, u.y);
    let hi = max(u.x, u.y);
    if (hi <= 0.0) {
        return 0;
    }
    if (lo >= 1.0) {
        return winding_units(last) - winding_units(first);
    }
    let c = clamp(lo, 0.0, 1.0);
    let d = clamp(hi, 0.0, 1.0);
    var left = c;
    if (hi > lo) {
        left = ((d - c) * (c + d) / 2.0 + max(hi - max(lo, 1.0), 0.0)) / (hi - lo);
    }
    return winding_units((last - first) * left);
}

// `document::snapped`.
fn snapped(cover: f32) -> f32 {
    if (cover < LEAST_COVER) {
        return 0.0;
    }
    if (cover > 1.0 - LEAST_COVER) {
        return 1.0;
    }
    return cover;
}

// `document::winding_cover`: under the rule (0 non-zero, 1 even-odd).
fn winding_cover(winding: i32, rule: u32) -> f32 {
    let a = f32(winding) / f32(WINDING_ONE);
    if (rule == 0u) {
        return snapped(min(abs(a), 1.0));
    }
    return snapped(abs(a - 2.0 * round(a / 2.0)));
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

// `fill_coverage` of the pixel of half sides `pix` round `p`: each component (a
// flat not Join starts one) wound together, folded by its head's op. The
// `count` flats begin at `first`.
fn fill_cov(p: vec2<f32>, pix: vec2<f32>, first: u32, count: u32, rule: u32, inverted: u32) -> f32 {
    var acc = 0.0;
    var at = first;
    var head = 0u;
    var winding = 0;
    var open = false;
    var drawn = false;
    for (var f = 0u; f < count; f++) {
        let n = u32(flat_data(at));
        let op = u32(flat_data(at + 2u));
        if (drawn && op != 1u) {
            acc = fold(acc, winding_cover(winding, rule), head);
        }
        if (!open || op != 1u) {
            head = op;
            winding = 0;
            drawn = false;
            open = true;
        }
        let pts = at + 3u;
        if (n >= 2u) {
            drawn = true;
            for (var i = 0u; i < n; i++) {
                winding += winding_area(p, pix, flat_point(pts + 2u * i), flat_point(pts + 2u * ((i + 1u) % n)));
            }
        }
        at = pts + 2u * n;
    }
    if (drawn) {
        acc = fold(acc, winding_cover(winding, rule), head);
    }
    return clamp(select(acc, 1.0 - acc, inverted == 1u), 0.0, 1.0);
}
