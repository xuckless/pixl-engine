// `clipfx::block_flow` between two luma planes and the masks carried by it
// (`keying::stabilise_masks`, `track_mask`).
// pass 0 a picture's luma; 1 the candidates lo..hi of every block (three
// words: the difference, dx, dy); 2 clears the counts; 3 the commonest shift
// (one thread); 4 the raw mask (source 1) blended with the last (source 0)
// moved by it (source 2); 5 the last mask (source 0) carried by its block's
// shift (source 1); 6 the picture `blend.x` of the way from source 0 to source
// 1 (`FlowFrames`), their blocks' shifts on source 2.
fn span() -> i32 {
    return 2 * flow_search() + 1;
}

// Whether (difference, dx, dy) `a` comes before `b`: the smaller difference,
// then the shorter shift, then its dx, then its dy.
fn before(a: vec3<f32>, b: vec3<f32>) -> bool {
    if (a.x != b.x) {
        return a.x < b.x;
    }
    let la = abs(a.y) + abs(a.z);
    let lb = abs(b.y) + abs(b.z);
    if (la != lb) {
        return la < lb;
    }
    if (a.y != b.y) {
        return a.y < b.y;
    }
    return a.z < b.z;
}

fn tone(k: u32, i: u32) -> f32 {
    let v = src_value(k, i);
    return (v + v + v) / 3.0;
}

fn matched(i: u32) {
    let size = vec2<i32>(flow_w(), flow_h());
    let block = flow_block();
    let corner = vec2<i32>(i32(i) % flow_across(), i32(i) / flow_across()) * block;
    var best = vec3<f32>(dst[3u * i], dst[3u * i + 1u], dst[3u * i + 2u]);
    if (flow_lo() == 0) {
        // Worse than any match.
        best = vec3<f32>(3.4e38, 0.0, 0.0);
    }
    for (var k = flow_lo(); k < flow_hi(); k++) {
        let d = vec2<i32>(k % span(), k / span()) - vec2<i32>(flow_search(), flow_search());
        let lo = max(corner, -d);
        let lo0 = max(lo, vec2<i32>(0, 0));
        let hi = min(min(corner + vec2<i32>(block, block), size), size - d);
        if (lo0.x >= hi.x || lo0.y >= hi.y) {
            continue;
        }
        var sum = 0.0;
        for (var y = lo0.y; y < hi.y; y++) {
            for (var x = lo0.x; x < hi.x; x++) {
                sum += abs(tone(0u, u32(y * size.x + x)) - tone(1u, u32((y + d.y) * size.x + x + d.x)));
            }
        }
        let found = vec3<f32>(sum / f32((hi.x - lo0.x) * (hi.y - lo0.y)), f32(d.x), f32(d.y));
        if (before(found, best)) {
            best = found;
        }
    }
    dst[3u * i] = best.x;
    dst[3u * i + 1u] = best.y;
    dst[3u * i + 2u] = best.z;
}

fn bin(i: u32) -> u32 {
    return u32((i32(src_value(0u, 3u * i + 2u)) + flow_search()) * span() + i32(src_value(0u, 3u * i + 1u)) + flow_search());
}

fn commonest() {
    let n = u32(flow_across() * flow_down());
    for (var i = 0u; i < n; i++) {
        tmp[bin(i)] += 1.0;
    }
    // As `before` orders: the greatest count is the least of its negative.
    var best = vec3<f32>(0.0, 0.0, 0.0);
    for (var i = 0u; i < n; i++) {
        let found = vec3<f32>(-tmp[bin(i)], src_value(0u, 3u * i + 1u), src_value(0u, 3u * i + 2u));
        if (before(found, best)) {
            best = found;
        }
    }
    dst[0] = best.y;
    dst[1] = best.z;
}

// The last mask (source 0) read from (x, y) moved back by (dx, dy), held to
// the picture.
fn moved(x: i32, y: i32, dx: f32, dy: f32) -> f32 {
    let sx = clamp(x - i32(dx), 0, flow_w() - 1);
    let sy = clamp(y - i32(dy), 0, flow_h() - 1);
    return src_value(0u, u32(sy * flow_w() + sx));
}

// The two entries a bilinear read at `at` meets among `n`, the ends held, and
// the second's weight.
fn pair(at: f32, n: i32) -> vec3<f32> {
    let held = clamp(at, 0.0, f32(max(n - 1, 0)));
    let k = floor(held);
    return vec3<f32>(k, min(k + 1.0, f32(max(n - 1, 0))), held - k);
}

fn shift_of(x: f32, y: f32) -> vec2<f32> {
    let at = 3u * (u32(y) * u32(flow_across()) + u32(x));
    return vec2<f32>(src_value(2u, at + 1u), src_value(2u, at + 2u));
}

fn between(i: u32, cx: i32, cy: i32) {
    let d = src_desc(0u);
    let p = vec2<f32>(f32(cx - d.x), f32(cy - d.y)) + 0.5;
    let block = f32(flow_block());
    let u = pair((p.x - 0.5 * block) / block, flow_across());
    let v = pair((p.y - 0.5 * block) / block, flow_down());
    let top = mix(shift_of(u.x, v.x), shift_of(u.y, v.x), u.z);
    let low = mix(shift_of(u.x, v.y), shift_of(u.y, v.y), u.z);
    let motion = mix(top, low, v.z);
    var sum = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    for (var k = 0u; k < 2u; k++) {
        let way = select(-flow_blend().x, 1.0 - flow_blend().x, k == 1u);
        let weight = select(1.0 - flow_blend().x, flow_blend().x, k == 1u);
        let sx = pair(p.x + motion.x * way - 0.5, flow_w());
        let sy = pair(p.y + motion.y * way - 0.5, flow_h());
        for (var c = 0u; c < 4u; c++) {
            let right = (c & 1u) == 1u;
            let below = c > 1u;
            let x = d.x + i32(select(sx.x, sx.y, right));
            let y = d.y + i32(select(sy.x, sy.y, below));
            let part = select(1.0 - sx.z, sx.z, right) * select(1.0 - sy.z, sy.z, below);
            let cover = part * weight * src_alpha(k, x, y);
            sum += vec4<f32>(src_rgb(k, x, y) * cover, cover);
        }
    }
    if (sum.w > 0.0) {
        put_rgb(i, sum.xyz / sum.w);
    } else {
        put_rgb(i, vec3<f32>(0.0, 0.0, 0.0));
    }
    put_alpha(i, sum.w);
}

fn body(i: u32, cx: i32, cy: i32) {
    let x = i32(i) % flow_w();
    let y = i32(i) / flow_w();
    switch flow_pass() {
        case 0u: {
            let c = src_rgb(0u, cx, cy);
            put(i, 0u, select(c.x, dot(flow_luma(), c), src_desc(0u).ch == 3u));
        }
        case 1u: {
            matched(i);
        }
        case 2u: {
            tmp[i] = 0.0;
        }
        case 3u: {
            commonest();
        }
        case 4u: {
            let was = moved(x, y, src_value(2u, 0u), src_value(2u, 1u));
            put(i, 0u, clamp((1.0 - flow_blend().x) * src_sample(1u, cx, cy, 0u) + flow_blend().x * was, 0.0, 1.0));
        }
        case 6u: {
            between(i, cx, cy);
        }
        default: {
            let bx = min(x / flow_block(), flow_across() - 1);
            let by = min(y / flow_block(), flow_down() - 1);
            let at = 3u * u32(by * flow_across() + bx);
            let p = src_value(0u, i);
            let d = moved(x, y, src_value(1u, at + 1u), src_value(1u, at + 2u)) - p;
            let a = clamp(flow_blend().y + flow_blend().x * abs(d), 0.0, 1.0);
            put(i, 0u, clamp(p + a * d, 0.0, 1.0));
        }
    }
}
