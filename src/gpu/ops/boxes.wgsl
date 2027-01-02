// `Boxes` (`graph/nodes/boxes.rs`, f64 there): rounded boxes, borders and
// shadows laid by `tpl_tiles.wgsl`, the same formulas in f32. Source 0 is the
// picture under them, unbound for clear.
//
// A record is 47 words: the rectangle it may touch (x0, y0, x1, y1, half
// open), the whole pixel its lengths count from, then the outer box's edges
// and radii, the fill; the inner box's edges, radii across and radii down,
// the border colour; the shadow box's edges and radii, sigma, its colour.
// Radii go top left, then clockwise. A layer a box lacks has alpha 0.

const RECORD_WORDS: u32 = 47u;

fn head_at() -> u32 {
    return boxes_table_at();
}

fn start_at(i: u32, x: i32, y: i32) -> vec4<f32> {
    return vec4<f32>(src_colour(0u, x, y), src_alpha(0u, x, y));
}

fn box_words(at: u32) -> vec4<f32> {
    return vec4<f32>(word(at), word(at + 1u), word(at + 2u), word(at + 3u));
}

// `boxes::segment` by its series in `h` (`asin` is too coarse in f32 near 0):
// 2 Σ C(2n, n) / 4ⁿ · h^(2n+3) / (2n+3), and `h` is at most √½.
fn box_segment(h: f32) -> f32 {
    var binomial = 1.0;
    var power = h * h * h;
    var sum = 0.0;
    for (var n = 0u; n < 12u; n++) {
        sum += 2.0 * binomial * power / f32(2u * n + 3u);
        binomial *= f32(2u * n + 1u) / f32(2u * n + 2u);
        power *= h * h;
    }
    return sum;
}

fn box_half(u: f32) -> f32 {
    return sqrt(max((1.0 - u) * (1.0 + u), 0.0));
}

// `boxes::quarter`.
fn box_quarter(a: f32, b: f32, c: f32, d: f32) -> f32 {
    let top = box_half(d);
    let bottom = box_half(c);
    var area = (d - c) * max(min(b, top) - a, 0.0);
    let lo = max(a, top);
    let hi = min(b, bottom);
    if (hi > lo) {
        let s = box_half(lo);
        let t = box_half(hi);
        let h = min(0.5 * length(vec2<f32>(hi - lo, s - t)), 0.70710677);
        area += (hi - lo) * (0.5 * (s + t) - c) + box_segment(h);
    }
    return area;
}

// `Rounded::area` of the pixel whose corner is `at`.
fn box_area(edges: vec4<f32>, rx: vec4<f32>, ry: vec4<f32>, at: vec2<f32>) -> f32 {
    let a0 = max(edges.x, at.x);
    let a1 = min(edges.z, at.x + 1.0);
    let b0 = max(edges.y, at.y);
    let b1 = min(edges.w, at.y + 1.0);
    if (!(a1 > a0 && b1 > b0)) {
        return 0.0;
    }
    var area = (a1 - a0) * (b1 - b0);
    for (var k = 0u; k < 4u; k++) {
        let r = vec2<f32>(rx[k], ry[k]);
        if (!(r.x > 0.0 && r.y > 0.0)) {
            continue;
        }
        var u = vec2<f32>((edges.x + r.x) - a1, (edges.x + r.x) - a0);
        if (k == 1u || k == 2u) {
            u = vec2<f32>(a0 - (edges.z - r.x), a1 - (edges.z - r.x));
        }
        var v = vec2<f32>((edges.y + r.y) - b1, (edges.y + r.y) - b0);
        if (k >= 2u) {
            v = vec2<f32>(b0 - (edges.w - r.y), b1 - (edges.w - r.y));
        }
        u = clamp(u, vec2<f32>(0.0), vec2<f32>(r.x));
        v = clamp(v, vec2<f32>(0.0), vec2<f32>(r.y));
        if (u.y > u.x && v.y > v.x) {
            let within = r.x * r.y * box_quarter(u.x / r.x, u.y / r.x, v.x / r.y, v.y / r.y);
            area -= (u.y - u.x) * (v.y - v.x) - within;
        }
    }
    return clamp(area, 0.0, 1.0);
}

// `boxes::erf`.
fn box_erf(x: f32) -> f32 {
    let t = 1.0 / (1.0 + 0.5 * abs(x));
    let series = -1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 + t * (-0.18628806 + t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277))))))));
    let tail = t * exp(series - x * x);
    return select(tail - 1.0, 1.0 - tail, x >= 0.0);
}

fn box_phi(at: f32, k: f32) -> f32 {
    return 0.5 * (1.0 + box_erf(at * k));
}

fn box_across(l: f32, r: f32, cx: f32, k: f32) -> f32 {
    return box_phi(r - cx, k) - box_phi(l - cx, k);
}

fn box_inset(r: f32, d: f32) -> f32 {
    if (d < r) {
        return r - sqrt(max(d * (2.0 * r - d), 0.0));
    }
    return 0.0;
}

// `Rounded::shadow`, its 8 strips (`SHADOW_STEPS`) and 4 sigma.
fn box_shadow(edges: vec4<f32>, radii: vec4<f32>, sigma: f32, at: vec2<f32>) -> f32 {
    if (sigma == 0.0) {
        return box_area(edges, radii, radii, at);
    }
    let centre = at + vec2<f32>(0.5);
    let k = 1.0 / (sigma * 1.4142135);
    let ya = min(edges.y + max(radii.x, radii.y), edges.w);
    let yb = max(edges.w - max(radii.z, radii.w), ya);
    var sum = (box_phi(yb - centre.y, k) - box_phi(ya - centre.y, k)) * box_across(edges.x, edges.z, centre.x, k);
    for (var band = 0u; band < 2u; band++) {
        let lo = max(select(yb, edges.y, band == 0u), centre.y - 4.0 * sigma);
        let hi = min(select(edges.w, ya, band == 0u), centre.y + 4.0 * sigma);
        if (!(hi > lo)) {
            continue;
        }
        let strip = (hi - lo) / 8.0;
        var above = box_phi(lo - centre.y, k);
        for (var n = 0u; n < 8u; n++) {
            let under = box_phi(lo + f32(n + 1u) * strip - centre.y, k);
            let m = lo + (f32(n) + 0.5) * strip;
            let left = edges.x + max(box_inset(radii.x, m - edges.y), box_inset(radii.w, edges.w - m));
            let right = edges.z - max(box_inset(radii.y, m - edges.y), box_inset(radii.z, edges.w - m));
            sum += (under - above) * box_across(left, max(right, left), centre.x, k);
            above = under;
        }
    }
    return sum;
}

fn box_over(below: vec4<f32>, colour: vec4<f32>, s: f32) -> vec4<f32> {
    if (s <= 0.0) {
        return below;
    }
    let a = s + below.w * (1.0 - s);
    return vec4<f32>((s * colour.xyz + (1.0 - s) * below.w * below.xyz) / a, a);
}

// The record at `r` laid on `below` (colour and alpha) at canvas pixel (x, y).
fn lay_record(r: u32, below: vec4<f32>, x: i32, y: i32) -> vec4<f32> {
    if (x < bitcast<i32>(p[r]) || y < bitcast<i32>(p[r + 1u]) || x >= bitcast<i32>(p[r + 2u]) || y >= bitcast<i32>(p[r + 3u])) {
        return below;
    }
    let at = vec2<f32>(f32(x - bitcast<i32>(p[r + 4u])), f32(y - bitcast<i32>(p[r + 5u])));
    let radii = box_words(r + 10u);
    let cover = box_area(box_words(r + 6u), radii, radii, at);
    var held = below;
    let shade = box_words(r + 43u);
    if (shade.w > 0.0 && cover < 1.0) {
        let lit = box_shadow(box_words(r + 34u), box_words(r + 38u), word(r + 42u), at);
        held = box_over(held, shade, shade.w * lit * (1.0 - cover));
    }
    let fill = box_words(r + 14u);
    let border = box_words(r + 30u);
    var ring = 0.0;
    if (border.w > 0.0) {
        ring = max(cover - box_area(box_words(r + 18u), box_words(r + 22u), box_words(r + 26u), at), 0.0);
    }
    if (ring == 0.0) {
        return box_over(held, fill, fill.w * cover);
    }
    let inside = (cover - ring) * fill.w + ring * (1.0 - border.w) * fill.w;
    let edge = ring * border.w;
    let share = inside + edge;
    return box_over(held, vec4<f32>((inside * fill.xyz + edge * border.xyz) / share, share), share);
}
