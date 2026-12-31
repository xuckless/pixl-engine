// `lens::Geometry::positions` on Gather: where each channel of a corrected
// pixel reads, and how the map squeezes it there. A map's displacement is
// worked out by itself (a model's excess over the identity times the offset
// from its centre), so neither a point nor its derivative is the difference
// of two canvas coordinates. A map's 16 words: on, kind, centre, radii,
// amount, 1 / zoom, then its model's (`lens::PlaneMap::words`).
fn lens_poly(kind: f32, at: u32, r: f32) -> f32 {
    let a = lens_maps(at);
    let b = lens_maps(at + 1u);
    let c = lens_maps(at + 2u);
    let r2 = r * r;
    switch i32(kind) {
        case 0: {
            return a * (r2 - 1.0);
        }
        case 1: {
            return a * r2 + b * r2 * r2;
        }
        case 2: {
            return a * (r2 * r - 1.0) + b * (r2 - 1.0) + c * (r - 1.0);
        }
        case 3: {
            return a + b * r + c * r2;
        }
        default: {
            return 0.0;
        }
    }
}

// atan(r) / r − 1, by its series near the axis.
fn atan_excess(r: f32) -> f32 {
    if (r < 0.25) {
        let r2 = r * r;
        return r2 * (-1.0 / 3.0 + r2 * (1.0 / 5.0 + r2 * (-1.0 / 7.0 + r2 * (1.0 / 9.0 - r2 / 11.0))));
    }
    return atan(r) / r - 1.0;
}

// A projection's g(θ) / θ (1 at the axis, k₁k₂ for Thoby's).
fn lens_projection(at: u32, t: f32) -> f32 {
    let k1 = lens_maps(at + 1u);
    let k2 = lens_maps(at + 2u);
    let kind = i32(lens_maps(at));
    if (t < 1e-4) {
        return select(1.0, k1 * k2, kind == 4);
    }
    switch kind {
        case 1: {
            return 2.0 * sin(t / 2.0) / t;
        }
        case 2: {
            return sin(t) / t;
        }
        case 3: {
            return 2.0 * tan(t / 2.0) / t;
        }
        case 4: {
            return k1 * sin(k2 * t) / t;
        }
        default: {
            return 1.0;
        }
    }
}

// s(r) − 1 of a radial model.
fn lens_excess(kind: f32, at: u32, r: f32) -> f32 {
    if (kind < 4.0) {
        return lens_poly(kind, at, r);
    }
    if (kind == 4.0) {
        let t = atan(r);
        let t2 = t * t;
        let e = atan_excess(r);
        let k0 = lens_maps(at);
        let more = t2 * (lens_maps(at + 1u) + t2 * (lens_maps(at + 2u) + t2 * lens_maps(at + 3u)));
        return lens_maps(at + 4u) + k0 * e + more * (1.0 + e);
    }
    let f = lens_maps(at);
    let t = atan(r / f);
    let g = lens_projection(at + 1u, t) * (1.0 + atan_excess(r / f));
    let poly = lens_maps(at + 4u);
    let s = lens_poly(poly, at + 5u, f * lens_projection(at + 1u, t) * t);
    return (g - 1.0) + g * s;
}

// How far map `m` moves the point `q`.
fn lens_shift(m: u32, q: vec2<f32>) -> vec2<f32> {
    let at = m * 16u;
    if (lens_maps(at) == 0.0) {
        return vec2<f32>(0.0, 0.0);
    }
    let kind = lens_maps(at + 1u);
    let radii = vec2<f32>(lens_maps(at + 4u), lens_maps(at + 5u));
    let amount = lens_maps(at + 6u);
    let zoom = lens_maps(at + 7u);
    let off = q - vec2<f32>(lens_maps(at + 2u), lens_maps(at + 3u));
    let u = off * zoom / radii;
    var moved = vec2<f32>(0.0, 0.0);
    if (kind == 6.0) {
        let r2 = dot(u, u);
        let k = at + 8u;
        let e = lens_maps(k) + r2 * (lens_maps(k + 1u) + r2 * (lens_maps(k + 2u) + r2 * lens_maps(k + 3u)));
        let p1 = lens_maps(k + 4u);
        let p2 = lens_maps(k + 5u);
        moved = e * u + vec2<f32>(
            p1 * (2.0 * u.x * u.y) + p2 * (r2 + 2.0 * u.x * u.x),
            p2 * (2.0 * u.x * u.y) + p1 * (r2 + 2.0 * u.y * u.y),
        );
    } else {
        moved = lens_excess(kind, at + 8u, length(u)) * u;
    }
    return off * (zoom - 1.0) + amount * moved * radii;
}

// How far channel `c` of the frame pixel at canvas point `q` reads from it.
fn lens_at(c: u32, q: vec2<f32>) -> vec2<f32> {
    if (lens_absolute() == 1u) {
        return lens_shift(c, q);
    }
    let green = lens_shift(1u, q);
    if (c == 1u) {
        return green;
    }
    return green + lens_shift(c, q + green);
}

fn lens_q(x: i32, y: i32) -> vec2<f32> {
    return vec2<f32>(f32(x + lens_ox()) + 0.5, f32(y + lens_oy()) + 0.5);
}

fn map(x: i32, y: i32, channel: u32) -> vec4<f32> {
    let q = lens_q(x, y);
    // A grey picture reads green's.
    let c = select(channel, 1u, out_desc().ch == 1u);
    let dx = lens_at(c, q + vec2<f32>(0.5, 0.0)) - lens_at(c, q - vec2<f32>(0.5, 0.0));
    let dy = lens_at(c, q + vec2<f32>(0.0, 0.5)) - lens_at(c, q - vec2<f32>(0.0, 0.5));
    let along = length(vec2<f32>(1.0 + dx.x, dy.x));
    let down = length(vec2<f32>(dx.y, 1.0 + dy.y));
    return vec4<f32>(q + lens_at(c, q), along, down);
}

fn post_alpha(x: i32, y: i32, a: f32) -> f32 {
    if (lens_transparent() == 0u) {
        return a;
    }
    let q = lens_q(x, y);
    let s = q + lens_at(1u, q);
    let canvas = lens_canvas();
    let out = max(max(-s.x, s.x - canvas.x), max(-s.y, s.y - canvas.y));
    return a * clamp(0.5 - out, 0.0, 1.0);
}
