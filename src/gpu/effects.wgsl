// The placed and tonal effects of a grade (wave 3, group 2): effects.rs's
// vignette, grain, colour grade and log wheels, and grade_run's selective
// colour, transcribed into f32. A pixel's place in the frame comes from the
// buffer's origin and width (`window`), so a region gets the full render's
// pixels. The tonal weights read the stage's luminance clamped, or in an
// HDR pipeline its tone on PQ's scale (grade_run's `ToneScale::tone`), the
// stage left for the working space first.

// effects.rs's `smoothstep`: the step at `lo` when the width is 0 or less.
fn fx_smoothstep(lo: f32, hi: f32, x: f32) -> f32 {
    if (hi <= lo) {
        return select(0.0, 1.0, x >= lo);
    }
    let t = clamp((x - lo) / (hi - lo), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

// The weights' tone of a colour of the stage: the 24 words at `at`
// (`effects::Tones`) are on, white, top, the luma's weights and the way out of
// the stage.
fn fx_tone(c: vec3<f32>, at: u32) -> f32 {
    let y = luma(move_through(c, at + 6u), at + 3u);
    if (p[at] == 1u) {
        return clamp(hdr_pq_inverse(max(y, 0.0) * word(at + 1u)) / word(at + 2u), 0.0, 1.0);
    }
    return clamp(y, 0.0, 1.0);
}

// `v + d` per channel where `d` is not 0 (`x + 0` would turn −0.0 into +0.0).
fn fx_add(c: vec3<f32>, d: vec3<f32>) -> vec3<f32> {
    return select(c + d, c, d == vec3<f32>(0.0, 0.0, 0.0));
}

// ── Vignette ────────────────────────────────────────────────────────────────

// VignetteShape::distance.
fn vignette_distance(a0: f32, b0: f32) -> f32 {
    let a = abs(a0);
    let b = abs(b0);
    let q = vignette_p();
    if (q == 2.0) {
        return sqrt(a * a + b * b);
    }
    return pow0(pow0(a, q) + pow0(b, q), 1.0 / q);
}

fn vignette(i: u32) {
    let w = vignette_width();
    let dx = f32(vignette_wx() + i % w) + 0.5 - vignette_cx();
    let dy = f32(vignette_wy() + i / w) + 0.5 - vignette_cy();
    let u = dx * vignette_cos() + dy * vignette_sin();
    let v = dy * vignette_cos() - dx * vignette_sin();
    let rho = vignette_distance(u / vignette_sx(), v / vignette_sy()) / vignette_corner();
    let f = fx_smoothstep(vignette_start(), vignette_start() + vignette_feather(), rho);
    if (f == 0.0) {
        return;
    }
    let c = pixel;
    switch vignette_style() {
        // Exposure, a darkening sparing the highlights by `protect`.
        case 0u: {
            var e = vignette_stops() * f;
            if (vignette_protect() > 0.0) {
                let l = fx_tone(c, vignette_tones_at());
                e = e * (1.0 - vignette_protect() * fx_smoothstep(0.5, 1.0, l));
            }
            if (e == 0.0) {
                return;
            }
            pixel = c * exp2(e);
        }
        // Colour priority: a lightening held where a channel would pass 1.
        case 1u: {
            let e = vignette_stops() * f;
            if (e == 0.0) {
                return;
            }
            var m = exp2(e);
            if (vignette_stops() > 0.0) {
                let top = max(max(c.x, c.y), c.z);
                if (top > 0.0) {
                    let room = max(1.0 / top, 1.0);
                    if (room < m) {
                        m = room;
                        atomicAdd(&bad[tally + vignette_counter()], 1u);
                    }
                }
            }
            if (m == 1.0) {
                return;
            }
            pixel = c * m;
        }
        // Paint overlay toward `target`.
        default: {
            let t = vignette_strength() * f;
            let target_ = vec3<f32>(vignette_target(), vignette_target(), vignette_target());
            pixel = c + t * (target_ - c);
        }
    }
}

// ── Grain ───────────────────────────────────────────────────────────────────

// An i32 as Rust's `i as u64`.
fn widen(i: i32) -> vec2<u32> {
    return vec2<u32>(u32(i), select(0u, 0xffffffffu, i < 0));
}

// effects.rs's `lattice`: the hash's top 23 bits k as (2k + 1) / 2²³ − 1.
fn lattice(stream: vec2<u32>, i: i32, j: i32) -> f32 {
    let a = mul64(widen(i), vec2<u32>(0x7f4a7c15u, 0x9e3779b9u));
    let b = mul64(widen(j), vec2<u32>(0x27d4eb4fu, 0xc2b2ae3du));
    // rotate_left(31): the low 33 bits up, the high 31 down.
    let r = vec2<u32>((b.x << 31u) | (b.y >> 1u), (b.y << 31u) | (b.x >> 1u));
    let h = mix64(stream ^ mix64(a ^ r));
    let k = f32(h.y >> 9u);
    return (2.0 * k + 1.0) * (1.0 / 8388608.0) - 1.0;
}

// effects.rs's `fade`.
fn fade(t: f32) -> f32 {
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
}

// Octave::at for stream `s` (0..6) on cells of `cell` pixels.
fn octave(s: u32, cell: f32, x: f32, y: f32) -> f32 {
    let at = grain_streams_at() + 2u * s;
    let stream = vec2<u32>(p[at], p[at + 1u]);
    let gx = x / cell;
    let gy = y / cell;
    let fx = floor(gx);
    let fy = floor(gy);
    let i = i32(fx);
    let j = i32(fy);
    let sx = fade(gx - fx);
    let sy = fade(gy - fy);
    let v00 = lattice(stream, i, j);
    let v10 = lattice(stream, i + 1, j);
    let v01 = lattice(stream, i, j + 1);
    let v11 = lattice(stream, i + 1, j + 1);
    let top = v00 + sx * (v10 - v00);
    let bottom = v01 + sx * (v11 - v01);
    return top + sy * (bottom - top);
}

// The two octaves of one noise, fine then coarse, at the grain's weights.
fn octaves(fine: u32, cell: f32, coarse: f32, x: f32, y: f32) -> f32 {
    var n = 0.0;
    if (grain_wf() > 0.0) {
        n = n + grain_wf() * octave(fine, cell, x, y);
    }
    if (grain_wc() > 0.0) {
        n = n + grain_wc() * octave(fine + 1u, coarse, x, y);
    }
    return n;
}

fn grain(i: u32) {
    let w = grain_width();
    let x = f32(grain_wx() + i % w) + 0.5;
    let y = f32(grain_wy() + i / w) + 0.5;
    var c = pixel;
    let l = fx_tone(c, grain_tones_at());
    var weight = 4.0 * l * (1.0 - l);
    if (grain_response_on() == 1u) {
        weight = spline(l, grain_response_at());
    }
    if (grain_amp() != 0.0) {
        let d = grain_amp() * octaves(0u, grain_cell(), grain_coarse(), x, y) * weight;
        c = fx_add(c, vec3<f32>(d, d, d));
    }
    if (grain_camp() != 0.0) {
        let na = octaves(2u, grain_chroma_cell(), grain_chroma_coarse(), x, y);
        let nb = octaves(4u, grain_chroma_cell(), grain_chroma_coarse(), x, y);
        let s = grain_camp() * weight;
        c = fx_add(c, s * (na * grain_axis_a() + nb * grain_axis_b()));
    }
    pixel = c;
}

// ── Colour grade and log wheels ─────────────────────────────────────────────

fn grade_wheel(k: u32) -> vec3<f32> {
    return vec3<f32>(color_grade_wheels(3u * k), color_grade_wheels(3u * k + 1u), color_grade_wheels(3u * k + 2u));
}

fn color_grade(i: u32) {
    let c = pixel;
    let l = fx_tone(c, color_grade_tones_at());
    var lb = l;
    if (color_grade_balance_on() == 1u) {
        lb = pow0(l, color_grade_exponent());
    }
    let delta = color_grade_delta();
    let ws = 1.0 - fx_smoothstep(1.0 / 3.0 - delta, 1.0 / 3.0 + delta, lb);
    let wh = fx_smoothstep(2.0 / 3.0 - delta, 2.0 / 3.0 + delta, lb);
    let wm = 1.0 - ws - wh;
    pixel = fx_add(c, ws * grade_wheel(0u) + wm * grade_wheel(1u) + wh * grade_wheel(2u) + grade_wheel(3u));
}

fn log_wheels(i: u32) {
    let c = pixel;
    let y = weighed(c, log_wheels_luma());
    let t = log_wheels_transition();
    let ws = 1.0 - fx_smoothstep(log_wheels_low() - t, log_wheels_low() + t, y);
    let wh = fx_smoothstep(log_wheels_high() - t, log_wheels_high() + t, y);
    pixel = fx_add(c, log_wheels_base() + ws * log_wheels_shadow() + wh * log_wheels_highlight());
}

// ── Selective colour ────────────────────────────────────────────────────────

fn selective_color(i: u32) {
    let rgb = clamp(pixel, vec3<f32>(0.0, 0.0, 0.0), vec3<f32>(1.0, 1.0, 1.0));
    let k = 1.0 - max(max(rgb.x, rgb.y), rgb.z);
    var cmyk = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    if (k < 1.0) {
        let inv = 1.0 - k;
        cmyk = vec4<f32>((1.0 - rgb.x - k) / inv, (1.0 - rgb.y - k) / inv, (1.0 - rgb.z - k) / inv, k);
    }
    // selective_weights: the families by the stable ascending order of
    // (c, m, y), Reds 0 … Magentas 5, Whites 6, Neutrals 7, Blacks 8.
    var w = array<f32, 9>(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    let cmy = cmyk.xyz;
    let hue = max(max(cmy.x, cmy.y), cmy.z);
    if (hue > 0.0) {
        var ord = vec3<u32>(0u, 1u, 2u);
        if (cmy[ord.x] > cmy[ord.y]) {
            ord = ord.yxz;
        }
        if (cmy[ord.y] > cmy[ord.z]) {
            ord = ord.xzy;
        }
        if (cmy[ord.x] > cmy[ord.y]) {
            ord = ord.yxz;
        }
        let row = ord.x * 2u + select(0u, 1u, ord.y > ord.z);
        var first = array<u32, 6>(1u, 5u, 1u, 2u, 3u, 4u);
        var second = array<u32, 6>(0u, 0u, 2u, 3u, 4u, 5u);
        let t = cmy[ord.y] / hue;
        w[first[row]] = w[first[row]] + hue * (1.0 - t);
        w[second[row]] = w[second[row]] + hue * t;
    }
    let achro = 1.0 - hue;
    let kk = cmyk.w;
    w[6] = w[6] + achro * max(1.0 - 2.0 * kk, 0.0);
    w[7] = w[7] + achro * (1.0 - abs(2.0 * kk - 1.0));
    w[8] = w[8] + achro * max(2.0 * kk - 1.0, 0.0);
    var out = cmyk;
    for (var a = 0u; a < selective_color_count(); a++) {
        let at = 5u * a;
        let weight = w[u32(selective_color_adjustments(at))];
        if (weight == 0.0) {
            continue;
        }
        let delta = vec4<f32>(
            selective_color_adjustments(at + 1u),
            selective_color_adjustments(at + 2u),
            selective_color_adjustments(at + 3u),
            selective_color_adjustments(at + 4u),
        );
        if (selective_color_relative() == 1u) {
            out = out + weight * delta * cmyk;
        } else {
            out = out + weight * delta;
        }
    }
    out = clamp(out, vec4<f32>(0.0, 0.0, 0.0, 0.0), vec4<f32>(1.0, 1.0, 1.0, 1.0));
    pixel = (vec3<f32>(1.0, 1.0, 1.0) - out.xyz) * (1.0 - out.w);
}
