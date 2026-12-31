
// `raw_scene::develop`'s finish: a pixel of dst, upright, from the
// white-balanced camera RGB on src0 (its kept column 0 and row 0 at
// (off_x, off_y) there): the highlight step after the demosaic, camera to
// linear PixlRGB, a DCP's tables (src1), its Diffused field on src2
// (`raw_diffused.wgsl`). Counts: flags[1] what the highlight step moved.
// Table words: five a table (hues, saturations, values, 1 for an sRGB value
// axis, where its entries are), then the entries, three each.
const DIFFUSED_FLOOR: f32 = 1e-3;

// `Orientation::source_of`, by EXIF's number.
fn source_of(x: i32, y: i32) -> vec2<i32> {
    let w = i32(raw_finish_kept_w()) - 1;
    let h = i32(raw_finish_kept_h()) - 1;
    switch raw_finish_orientation() {
        case 2u: {
            return vec2<i32>(w - x, y);
        }
        case 3u: {
            return vec2<i32>(w - x, h - y);
        }
        case 4u: {
            return vec2<i32>(x, h - y);
        }
        case 5u: {
            return vec2<i32>(y, x);
        }
        case 6u: {
            return vec2<i32>(y, h - x);
        }
        case 7u: {
            return vec2<i32>(w - y, h - x);
        }
        case 8u: {
            return vec2<i32>(w - y, x);
        }
        default: {
            return vec2<i32>(x, y);
        }
    }
}

fn clip(c: vec3<f32>) -> vec3<f32> {
    let over = c > vec3<f32>(1.0, 1.0, 1.0);
    let n = u32(over.x) + u32(over.y) + u32(over.z);
    if (n > 0u) {
        atomicAdd(&flags[1], n);
    }
    return select(c, vec3<f32>(1.0, 1.0, 1.0), over);
}

// dcraw's luminance and chroma.
fn opponent(c: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(c.x + c.y + c.z, 1.7320508 * c.x - 1.7320508 * c.y, -c.x - c.y + 2.0 * c.z);
}

// `blend_pixel`.
fn blend(c: vec3<f32>) -> vec3<f32> {
    if (!any(c > vec3<f32>(1.0, 1.0, 1.0))) {
        return c;
    }
    atomicAdd(&flags[1], 1u);
    var l = opponent(c);
    let held = opponent(min(c, vec3<f32>(1.0, 1.0, 1.0)));
    let s0 = l.y * l.y + l.z * l.z;
    let s1 = held.y * held.y + held.z * held.z;
    if (s0 > 0.0) {
        let ratio = sqrt(s1 / s0);
        l.y *= ratio;
        l.z *= ratio;
    }
    let a = 0.8660254 * l.y;
    return vec3<f32>(l.x + a - 0.5 * l.z, l.x - a - 0.5 * l.z, l.x + l.z) / 3.0;
}

// Three of src2's words at a block, `stride` apart, bilinear between block
// centres (`bands::Diffused::at`).
fn field(at: u32, stride: u32, f: vec2<f32>) -> vec3<f32> {
    let w = raw_finish_blocks_w();
    let x0 = u32(floor(f.x));
    let y0 = u32(floor(f.y));
    let x1 = min(x0 + 1u, w - 1u);
    let y1 = min(y0 + 1u, raw_finish_blocks_h() - 1u);
    var v = vec3<f32>(0.0, 0.0, 0.0);
    for (var c = 0u; c < 3u; c++) {
        let a = src_value(2u, at + stride * (y0 * w + x0) + c);
        let b = src_value(2u, at + stride * (y0 * w + x1) + c);
        let d = src_value(2u, at + stride * (y1 * w + x0) + c);
        let e = src_value(2u, at + stride * (y1 * w + x1) + c);
        let top = a + (b - a) * (f.x - f32(x0));
        let bottom = d + (e - d) * (f.x - f32(x0));
        v[c] = top + (bottom - top) * (f.y - f32(y0));
    }
    return v;
}

// `diffused_pixel` at a kept pixel.
fn diffused(c: vec3<f32>, kept: vec2<i32>) -> vec3<f32> {
    let centre = raw_finish_centre() + vec2<f32>(kept) * raw_finish_pitch();
    let last = vec2<f32>(f32(raw_finish_blocks_w() - 1u), f32(raw_finish_blocks_h() - 1u));
    let f = clamp(centre / 6.0 - vec2<f32>(0.5, 0.5), vec2<f32>(0.0, 0.0), last);
    let w = field(raw_finish_clip_at(), 3u, f);
    if (all(w == vec3<f32>(0.0, 0.0, 0.0))) {
        return c;
    }
    let neutral = vec3<f32>(1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0);
    let known = 1.0 - min(min(w.x, w.y), w.z);
    let r = neutral + (field(0u, 4u, f) - neutral) * known;
    let a = vec3<f32>(1.0, 1.0, 1.0) - w + vec3<f32>(DIFFUSED_FLOOR, DIFFUSED_FLOOR, DIFFUSED_FLOOR);
    let num = a.x * c.x + a.y * c.y + a.z * c.z;
    let den = a.x * r.x + a.y * r.y + a.z * r.z;
    var sum = 0.0;
    if (den > 0.0) {
        sum = num / den;
    }
    for (var k = 0u; k < 3u; k++) {
        if (r[k] > 0.0) {
            sum = max(sum, w[k] * c[k] / r[k]);
        }
    }
    let v = c + w * max(sum * r - c, vec3<f32>(0.0, 0.0, 0.0));
    if (any(v != c)) {
        atomicAdd(&flags[1], 1u);
    }
    return v;
}

fn srgb_encode(v: f32) -> f32 {
    if (v <= 0.0031308) {
        return 12.92 * v;
    }
    return 1.055 * pow(v, 1.0 / 2.4) - 0.055;
}

fn srgb_decode(e: f32) -> f32 {
    if (e <= 0.04045) {
        return e / 12.92;
    }
    return pow((e + 0.055) / 1.055, 2.4);
}

// `HueSatMap::lookup`'s axis: the lower index and the fraction to the next.
fn axis(x: f32, n: u32) -> vec2<f32> {
    if (n <= 1u) {
        return vec2<f32>(0.0, 0.0);
    }
    let f = clamp(x, 0.0, 1.0) * f32(n - 1u);
    let i = min(floor(f), f32(n - 2u));
    return vec2<f32>(i, f - i);
}

// `HueSatMap::apply_encoded` with table `k`: the colour in xyz, 1 in w when
// an entry moved it.
fn through_table(c: vec3<f32>, k: u32) -> vec4<f32> {
    let hues = src1[5u * k];
    let sats = src1[5u * k + 1u];
    let vals = src1[5u * k + 2u];
    let srgb = src1[5u * k + 3u] == 1u;
    let at = src1[5u * k + 4u];
    let held = max(c, vec3<f32>(0.0, 0.0, 0.0));
    let hsv = rgb_to_hsv(held);
    if (hsv.z <= 0.0) {
        return vec4<f32>(c, 0.0);
    }
    var e = hsv.z;
    if (srgb) {
        e = srgb_encode(hsv.z);
    }
    let hf = hsv.x / 360.0 * f32(hues);
    let h = vec2<f32>(floor(hf), hf - floor(hf));
    let s = axis(hsv.y, sats);
    let v = axis(min(e, 1.0), vals);
    var entry = vec3<f32>(0.0, 0.0, 0.0);
    for (var j = 0u; j < 8u; j++) {
        let up = vec3<u32>(j & 1u, (j >> 1u) & 1u, j >> 2u);
        let t = select(vec3<f32>(1.0 - h.y, 1.0 - s.y, 1.0 - v.y), vec3<f32>(h.y, s.y, v.y), up == vec3<u32>(1u, 1u, 1u));
        let weight = t.x * t.y * t.z;
        if (weight == 0.0) {
            continue;
        }
        let row = (u32(v.x) + up.z) * hues + (u32(h.x) + up.x) % hues;
        let o = at + 3u * (row * sats + u32(s.x) + up.y);
        entry += weight * vec3<f32>(src_value(1u, o), src_value(1u, o + 1u), src_value(1u, o + 2u));
    }
    if (entry.x == 0.0 && entry.y == 1.0 && entry.z == 1.0) {
        return vec4<f32>(c, 0.0);
    }
    var value = hsv.z * entry.z;
    if (srgb) {
        value = srgb_decode(e * entry.z);
    }
    let looked = hsv_to_rgb(hsv.x + entry.x, clamp(hsv.y * entry.y, 0.0, 1.0), value);
    return vec4<f32>(select(c + (looked - held), looked, held == c), 1.0);
}

fn kernel(i: u32) {
    let d = out_desc();
    let kept = source_of(d.x + i32(i % d.w), d.y + i32(i / d.w));
    var c = src_rgb(0u, kept.x + raw_finish_off_x(), kept.y + raw_finish_off_y());
    switch raw_finish_after() {
        case 1u: {
            c = clip(c);
        }
        case 2u: {
            c = blend(c);
        }
        case 3u: {
            c = diffused(c, kept);
        }
        default: {}
    }
    c = vec3<f32>(dot(raw_finish_to_working(0u), c), dot(raw_finish_to_working(1u), c), dot(raw_finish_to_working(2u), c));
    if (raw_finish_tables() > 0u) {
        var q = vec3<f32>(dot(raw_finish_to_prophoto(0u), c), dot(raw_finish_to_prophoto(1u), c), dot(raw_finish_to_prophoto(2u), c));
        var moved = 0.0;
        for (var k = 0u; k < raw_finish_tables(); k++) {
            let t = through_table(q, k);
            q = t.xyz;
            moved += t.w;
        }
        if (moved > 0.0) {
            c = vec3<f32>(dot(raw_finish_from_prophoto(0u), q), dot(raw_finish_from_prophoto(1u), q), dot(raw_finish_from_prophoto(2u), q));
        }
    }
    put_rgb(i, c);
}
