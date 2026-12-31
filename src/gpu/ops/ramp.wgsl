// `RampFill` in f32 (f64 there): `shape` 0 from `from` along `axis`, whose
// squared length is `lead`; 1 between the circles of `ramp_fill::Cone`.
// `spread` 0 Pad, 1 Reflect, 2 Repeat. `stops` holds five words each:
// position, colour, alpha.
fn along(p: vec2<f32>) -> f32 {
    let d = p - ramp_start();
    let axis = ramp_axis();
    let lead = ramp_lead();
    if (ramp_shape() == 0u) {
        return select(1.0, dot(d, axis) / lead, lead > 0.0);
    }
    let r0 = ramp_focus_radius();
    let half_b = dot(d, axis) + r0 * ramp_growth();
    let outside = dot(d, d) - r0 * r0;
    return (sqrt(max(half_b * half_b + lead * outside, 0.0)) - half_b) / lead;
}

fn spread_of(t: f32) -> f32 {
    switch ramp_spread() {
        case 1u: {
            return 1.0 - abs(t - 2.0 * floor(t / 2.0) - 1.0);
        }
        case 2u: {
            return t - floor(t);
        }
        default: {
            return clamp(t, 0.0, 1.0);
        }
    }
}

fn stop_colour(k: u32) -> vec4<f32> {
    return vec4<f32>(ramp_stops(5u * k + 1u), ramp_stops(5u * k + 2u), ramp_stops(5u * k + 3u), ramp_stops(5u * k + 4u));
}

fn body(i: u32, x: i32, y: i32) {
    let p = (vec2<f32>(f32(x), f32(y)) + vec2<f32>(0.5, 0.5)) / ramp_per_canvas();
    let at = vec3<f32>(p, 1.0);
    let t = spread_of(along(vec2<f32>(dot(ramp_row_x(), at), dot(ramp_row_y(), at))));
    let n = ramp_stop_count();
    var next = 0u;
    while (next < n && ramp_stops(5u * next) <= t) {
        next++;
    }
    var c = stop_colour(min(max(next, 1u) - 1u, n - 1u));
    if (next > 0u && next < n) {
        let from_t = ramp_stops(5u * (next - 1u));
        c = mix(c, stop_colour(next), (t - from_t) / (ramp_stops(5u * next) - from_t));
    }
    put_rgb(i, c.rgb);
    put_alpha(i, c.a);
}
