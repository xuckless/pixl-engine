
// grade.rs's blend formulas, `a` the backdrop and `b` the source, the mode
// by its place in `BLEND_MODES`: 0 Normal, 1 Dissolve, 2 Darken, 3 Multiply,
// 4 ColorBurn, 5 LinearBurn, 6 DarkerColor, 7 Lighten, 8 Screen, 9
// ColorDodge, 10 Add, 11 LighterColor, 12 Overlay, 13 SoftLight, 14
// HardLight, 15 VividLight, 16 LinearLight, 17 PinLight, 18 HardMix, 19
// Difference, 20 Exclusion, 21 Subtract, 22 Divide, 23 Hue, 24 Saturation,
// 25 Color, 26 Luminosity.

fn bl_hard_light(a: f32, b: f32) -> f32 {
    if (b <= 0.5) {
        return 2.0 * a * b;
    }
    return 1.0 - 2.0 * (1.0 - a) * (1.0 - b);
}

fn bl_soft_light(a: f32, b: f32) -> f32 {
    if (b <= 0.5) {
        return a - (1.0 - 2.0 * b) * a * (1.0 - a);
    }
    var d = sqrt(a);
    if (a <= 0.25) {
        d = ((16.0 * a - 12.0) * a + 4.0) * a;
    }
    return a + (2.0 * b - 1.0) * (d - a);
}

fn bl_color_burn(a: f32, b: f32) -> f32 {
    if (a >= 1.0) {
        return 1.0;
    }
    if (b <= 0.0) {
        return 0.0;
    }
    return 1.0 - min((1.0 - a) / b, 1.0);
}

fn bl_color_dodge(a: f32, b: f32) -> f32 {
    if (a <= 0.0) {
        return 0.0;
    }
    if (b >= 1.0) {
        return 1.0;
    }
    return min(a / (1.0 - b), 1.0);
}

fn bl_vivid_light_edged(a: f32, b: f32) -> f32 {
    let edge = 1e-4;
    if (b <= 0.5) {
        if (a >= 1.0 - edge) {
            return 1.0;
        }
        if (b <= 0.0) {
            return 0.0;
        }
        return 1.0 - min((1.0 - a) / (2.0 * b), 1.0);
    }
    if (a <= edge) {
        return 0.0;
    }
    if (b >= 1.0) {
        return 1.0;
    }
    return min(a / (2.0 * (1.0 - b)), 1.0);
}

fn blend_channel(mode: u32, a: f32, b: f32) -> f32 {
    switch mode {
        case 2u: {
            return min(a, b);
        }
        case 3u: {
            return a * b;
        }
        case 4u: {
            return bl_color_burn(a, b);
        }
        case 5u: {
            return max(a + b - 1.0, 0.0);
        }
        case 7u: {
            return max(a, b);
        }
        case 8u: {
            return 1.0 - (1.0 - a) * (1.0 - b);
        }
        case 9u: {
            return bl_color_dodge(a, b);
        }
        case 10u: {
            return a + b;
        }
        case 12u: {
            return bl_hard_light(b, a);
        }
        case 13u: {
            return bl_soft_light(a, b);
        }
        case 14u: {
            return bl_hard_light(a, b);
        }
        case 15u: {
            if (b <= 0.0) {
                return 0.0;
            }
            if (b >= 1.0) {
                return 1.0;
            }
            if (b <= 0.5) {
                return bl_color_burn(a, 2.0 * b);
            }
            return bl_color_dodge(a, 2.0 * (b - 0.5));
        }
        case 16u: {
            return clamp(a + 2.0 * b - 1.0, 0.0, 1.0);
        }
        case 17u: {
            if (b <= 0.5) {
                return min(a, 2.0 * b);
            }
            return max(a, 2.0 * b - 1.0);
        }
        case 18u: {
            return select(0.0, 1.0, bl_vivid_light_edged(a, b) >= 0.5 - 1e-6);
        }
        case 19u: {
            return abs(a - b);
        }
        case 20u: {
            return a + b - 2.0 * a * b;
        }
        case 21u: {
            return max(a - b, 0.0);
        }
        case 22u: {
            if (b <= 0.0) {
                return select(1.0, 0.0, a <= 0.0);
            }
            return min(a / b, 1.0);
        }
        default: {
            return b;
        }
    }
}

fn bl_lum(c: vec3<f32>) -> f32 {
    return 0.3 * c.x + 0.59 * c.y + 0.11 * c.z;
}

fn bl_sat(c: vec3<f32>) -> f32 {
    return max(max(c.x, c.y), c.z) - min(min(c.x, c.y), c.z);
}

// `set_sat`: the channels' order by a stable sort (ties keep R, G, B order).
fn bl_set_sat(c: vec3<f32>, s: f32) -> vec3<f32> {
    var i0 = 0u;
    var i1 = 1u;
    var i2 = 2u;
    if (c[i1] < c[i0]) {
        let t = i0;
        i0 = i1;
        i1 = t;
    }
    if (c[i2] < c[i1]) {
        let t = i1;
        i1 = i2;
        i2 = t;
        if (c[i1] < c[i0]) {
            let u = i0;
            i0 = i1;
            i1 = u;
        }
    }
    var out = vec3<f32>(0.0, 0.0, 0.0);
    if (c[i2] > c[i0]) {
        out[i1] = (c[i1] - c[i0]) * s / (c[i2] - c[i0]);
        out[i2] = s;
    }
    return out;
}

fn bl_set_lum(c: vec3<f32>, l: f32) -> vec3<f32> {
    let d = l - bl_lum(c);
    let moved = c + vec3<f32>(d, d, d);
    let lm = bl_lum(moved);
    let n = min(min(moved.x, moved.y), moved.z);
    let x = max(max(moved.x, moved.y), moved.z);
    var out = moved;
    if (n < 0.0) {
        let den = lm - n;
        for (var k = 0u; k < 3u; k++) {
            out[k] = select(lm, lm + (out[k] - lm) * lm / den, lm > 0.0 && den > 0.0);
        }
    }
    if (x > 1.0) {
        let den = x - lm;
        for (var k = 0u; k < 3u; k++) {
            out[k] = select(lm, lm + (out[k] - lm) * (1.0 - lm) / den, lm < 1.0 && den > 0.0);
        }
    }
    return out;
}

fn blend_rgb(mode: u32, a: vec3<f32>, b: vec3<f32>) -> vec3<f32> {
    switch mode {
        case 23u: {
            return bl_set_lum(bl_set_sat(b, bl_sat(a)), bl_lum(a));
        }
        case 24u: {
            return bl_set_lum(bl_set_sat(a, bl_sat(b)), bl_lum(a));
        }
        case 25u: {
            return bl_set_lum(b, bl_lum(a));
        }
        case 26u: {
            return bl_set_lum(a, bl_lum(b));
        }
        case 6u: {
            return select(a, b, bl_lum(b) < bl_lum(a));
        }
        case 11u: {
            return select(a, b, bl_lum(b) > bl_lum(a));
        }
        default: {
            return vec3<f32>(blend_channel(mode, a.x, b.x), blend_channel(mode, a.y, b.y), blend_channel(mode, a.z, b.z));
        }
    }
}
