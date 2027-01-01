// `RampFill` in f32 (f64 there), shared by `ramp.wgsl` and the run of paths
// (`tpl_paths.wgsl`): `shape` 0 from `start` along `axis`, whose squared length
// is `lead`; 1 between the circles of `ramp_fill::Cone`. `spread` 0 Pad, 1
// Reflect, 2 Repeat. The includer loads `ramp_head` and gives `ramp_stop(i)`,
// the stops' words, five each: position, colour, alpha.
struct RampHead {
    row_x: vec3<f32>,
    row_y: vec3<f32>,
    shape: u32,
    spread: u32,
    start: vec2<f32>,
    axis: vec2<f32>,
    lead: f32,
    focus_radius: f32,
    growth: f32,
    stop_count: u32,
}

var<private> ramp_head: RampHead;

fn ramp_along(p: vec2<f32>) -> f32 {
    let d = p - ramp_head.start;
    let axis = ramp_head.axis;
    let lead = ramp_head.lead;
    if (ramp_head.shape == 0u) {
        return select(1.0, dot(d, axis) / lead, lead > 0.0);
    }
    let r0 = ramp_head.focus_radius;
    let half_b = dot(d, axis) + r0 * ramp_head.growth;
    let outside = dot(d, d) - r0 * r0;
    return (sqrt(max(half_b * half_b + lead * outside, 0.0)) - half_b) / lead;
}

fn ramp_spread_of(t: f32) -> f32 {
    switch ramp_head.spread {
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

fn ramp_stop_colour(k: u32) -> vec4<f32> {
    return vec4<f32>(ramp_stop(5u * k + 1u), ramp_stop(5u * k + 2u), ramp_stop(5u * k + 3u), ramp_stop(5u * k + 4u));
}

// The colour and alpha at the canvas point `p`.
fn ramp_at(p: vec2<f32>) -> vec4<f32> {
    let at = vec3<f32>(p, 1.0);
    let t = ramp_spread_of(ramp_along(vec2<f32>(dot(ramp_head.row_x, at), dot(ramp_head.row_y, at))));
    let n = ramp_head.stop_count;
    var next = 0u;
    while (next < n && ramp_stop(5u * next) <= t) {
        next++;
    }
    var c = ramp_stop_colour(min(max(next, 1u) - 1u, n - 1u));
    if (next > 0u && next < n) {
        let from_t = ramp_stop(5u * (next - 1u));
        c = mix(c, ramp_stop_colour(next), (t - from_t) / (ramp_stop(5u * next) - from_t));
    }
    return c;
}
