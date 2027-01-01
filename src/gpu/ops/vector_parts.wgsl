// The coverage and paint of a document path, shared by `vector.wgsl` and the
// run of paths (`tpl_paths.wgsl`): the path's header is loaded into `ink` from
// its 26 words in `p` (`kernels::PathInk::shape`), and the includer gives
// `list_word(i)`, the words of its lists, and `shape_data(i)`, its stops (four
// words each) and then a stroke's width profile (position and multiplier).
//
// The lists are `vector_tiles`': for each tile (a square of the canvas
// `ink.side` canvas pixels long on whole multiples of it, `ink.tile_count` of
// them from `ink.tile_first`) where its entries begin and end, the entries (a
// group, the winding of what is not listed, a count of segments and one of
// steps, the segments, the steps: `2 segment + end`, the top bit for -1), at
// `ink.groups` the groups and at `ink.segments` the segments. A fill's group is
// its op (`fold`), its segment
// two points. A stroke's group is a run (a loop, the caps at its start and end
// (0 Butt, 1 Round, 2 Square), the arc length where it begins and its
// subpath's whole), its segment two points, the arc length where it begins,
// flags (1 first, 2 last, 4 a run of one point, 8 joined), the segment it joins
// and the way from its first point to its second: a dash shorter than a pixel
// has lost its direction in the two points.
struct Ink {
    cover: u32,
    kind: u32,
    per_canvas: vec2<f32>,
    a: vec2<f32>,
    b: vec2<f32>,
    radius: f32,
    solid: vec3<f32>,
    stop_count: u32,
    rule: u32,
    inverted: u32,
    width: f32,
    opacity: f32,
    aligned: u32,
    profile_count: u32,
    side: f32,
    tile_first: vec2<i32>,
    tile_count: vec2<i32>,
    groups: u32,
    segments: u32,
}

var<private> ink: Ink;

fn load_ink(at: u32) {
    ink = Ink(
        p[at],
        p[at + 1u],
        vec2<f32>(word(at + 2u), word(at + 3u)),
        vec2<f32>(word(at + 4u), word(at + 5u)),
        vec2<f32>(word(at + 6u), word(at + 7u)),
        word(at + 8u),
        vec3<f32>(word(at + 9u), word(at + 10u), word(at + 11u)),
        p[at + 12u],
        p[at + 13u],
        p[at + 14u],
        word(at + 15u),
        word(at + 16u),
        p[at + 17u],
        p[at + 18u],
        word(at + 19u),
        bitcast<vec2<i32>>(vec2<u32>(p[at + 20u], p[at + 21u])),
        vec2<i32>(i32(p[at + 22u]), i32(p[at + 23u])),
        p[at + 24u],
        p[at + 25u],
    );
}

const FILL_SEGMENT: u32 = 4u;
const STROKE_RUN: u32 = 5u;
const STROKE_SEGMENT: u32 = 9u;
const DOWN: u32 = 0x80000000u;

fn flat_data(i: u32) -> f32 {
    return bitcast<f32>(list_word(i));
}

// Where the entries of the tile the canvas point `p` lies in, or of the nearest
// one of the region, begin and end.
fn tile_entries(p: vec2<f32>) -> vec2<u32> {
    let last = ink.tile_count - vec2<i32>(1);
    let t = clamp(vec2<i32>(floor(p / ink.side)) - ink.tile_first, vec2<i32>(0), last);
    let k = u32(t.y * ink.tile_count.x + t.x);
    return vec2<u32>(list_word(k), list_word(k + 1u));
}

// What the `count` steps at `at` add to the winding at height `y`.
fn steps_winding(at: u32, count: u32, y: f32, stride: u32) -> i32 {
    var wn = 0;
    for (var k = 0u; k < count; k++) {
        let r = list_word(at + k);
        let s = r & ~DOWN;
        if (flat_data(ink.segments + stride * (s >> 1u) + 1u + 2u * (s & 1u)) > y) {
            wn += select(1i, -1i, (r & DOWN) != 0u);
        }
    }
    return wn;
}

// `fill_coverage` from the tile's list.
fn fill_tiled(p: vec2<f32>, entries: vec2<u32>) -> f32 {
    let rule = ink.rule;
    var acc = 0.0;
    var at = entries.x;
    while (at < entries.y) {
        let group = list_word(at);
        let listed = list_word(at + 2u);
        let steps = list_word(at + 3u);
        var wn = bitcast<i32>(list_word(at + 1u));
        var dmin = 3.4e38;
        at += 4u;
        for (var k = 0u; k < listed; k++) {
            let s = ink.segments + FILL_SEGMENT * list_word(at + k);
            let a = flat_point(s);
            let b = flat_point(s + 2u);
            dmin = min(dmin, seg_dist(p, a, b));
            if (rule == 0u) {
                wn += winds(p, a, b);
            } else if (crosses(p, a, b)) {
                wn += 1;
            }
        }
        at += listed;
        wn += steps_winding(at, steps, p.y, FILL_SEGMENT);
        at += steps;
        let inside = select((wn & 1) != 0, wn != 0, rule == 0u);
        let cov = clamp(0.5 - select(dmin, -dmin, inside), 0.0, 1.0);
        acc = fold(acc, cov, list_word(ink.groups + group));
    }
    return clamp(select(acc, 1.0 - acc, ink.inverted == 1u), 0.0, 1.0);
}

// `StrokeRun::width_at`, the profile's multiplier (`WidthProfile::at`) at
// `arc` along the run at `run`.
fn width_at(run: u32, arc: f32) -> f32 {
    let n = ink.profile_count;
    if (n == 0u) {
        return ink.width;
    }
    let total = flat_data(run + 4u);
    var t = 0.0;
    if (total > 0.0) {
        t = clamp((flat_data(run + 3u) + arc) / total, 0.0, 1.0);
    }
    let first = 4u * ink.stop_count;
    var times = shape_data(first + 1u);
    for (var i = 1u; i < n; i++) {
        let a = vec2<f32>(shape_data(first + 2u * i - 2u), shape_data(first + 2u * i - 1u));
        let b = vec2<f32>(shape_data(first + 2u * i), shape_data(first + 2u * i + 1u));
        if (t > a.x) {
            times = mix(a.y, b.y, min((t - a.x) / (b.x - a.x), 1.0));
        }
    }
    return ink.width * times;
}

// How far along the segment at `s` `p` lies.
fn along(p: vec2<f32>, s: u32) -> f32 {
    let a = flat_point(s);
    let d = flat_point(s + 7u);
    return ((p.x - a.x) * d.x + (p.y - a.y) * d.y) / (d.x * d.x + d.y * d.y);
}

// The least `open_excess` of the run at `run` over the `listed` segments at
// `at`.
fn open_excess(p: vec2<f32>, run: u32, at: u32, listed: u32) -> f32 {
    let caps = vec2<u32>(u32(flat_data(run + 1u)), u32(flat_data(run + 2u)));
    var m = 3.4e38;
    for (var j = 0u; j < listed; j++) {
        let s = ink.segments + STROKE_SEGMENT * list_word(at + j);
        let a = flat_point(s);
        let b = flat_point(s + 2u);
        let arc = flat_data(s + 4u);
        let flags = list_word(s + 5u);
        if ((flags & 4u) != 0u) {
            m = min(m, length(p - a) - width_at(run, 0.0) / 2.0);
            continue;
        }
        let d = flat_point(s + 7u);
        let dd = d.x * d.x + d.y * d.y;
        if (dd <= 0.0) {
            continue;
        }
        let l = sqrt(dd);
        let t = along(p, s);
        let across = abs((p.x - a.x) * d.y - (p.y - a.y) * d.x) / l;
        let hw = width_at(run, arc + clamp(t, 0.0, 1.0) * l) / 2.0;
        // How far past the path's own start and end `p` lies.
        let past = vec2<f32>(-t * l, (t - 1.0) * l);
        let here = vec2<bool>((flags & 1u) != 0u, (flags & 2u) != 0u);
        var body = across - hw;
        for (var k = 0u; k < 2u; k++) {
            if (here[k] && caps[k] == 0u) {
                body = max(body, past[k]);
            }
        }
        for (var k = 0u; k < 2u; k++) {
            if (!here[k] || past[k] <= 0.0) {
                continue;
            }
            if (caps[k] == 0u) {
                m = min(m, body);
            } else if (caps[k] == 1u) {
                m = min(m, length(p - select(a, b, k == 1u)) - hw);
            } else {
                m = min(m, length(vec2<f32>(across, max(past[k] - hw, 0.0))) - hw);
            }
        }
        if (t >= 0.0 && t <= 1.0) {
            m = min(m, body);
        } else if (t < 0.0 && (flags & 8u) != 0u) {
            // A join covers the wedge between its two segments only.
            let prev = ink.segments + STROKE_SEGMENT * list_word(s + 6u);
            if (along(p, prev) >= 1.0) {
                m = min(m, length(p - a) - hw);
            }
        }
    }
    return m;
}

// How far `p` lies outside the band of the loop at `run` (negative inside),
// each segment reaching as far as its own width there (`band_excess`); `wn`
// the winding of what is not listed.
fn loop_excess(p: vec2<f32>, run: u32, at: u32, listed: u32, wn: i32) -> f32 {
    let share = select(1.0, 0.5, ink.aligned == 1u);
    var near = 3.4e38;
    var past = 3.4e38;
    var odd = (wn & 1) != 0;
    for (var j = 0u; j < listed; j++) {
        let s = ink.segments + STROKE_SEGMENT * list_word(at + j);
        let a = flat_point(s);
        let b = flat_point(s + 2u);
        let d = seg_near(p, a, b);
        near = min(near, d.x);
        past = min(past, d.x - share * width_at(run, flat_data(s + 4u) + d.y * length(b - a)));
        if (crosses(p, a, b)) {
            odd = !odd;
        }
    }
    if (ink.aligned == 1u) {
        return past;
    }
    return select(near, max(past, -near), odd == (ink.aligned == 0u));
}

// `vector_tiles::Stroke::coverage`: the most of the runs' bands, times the
// stroke's opacity.
fn stroke_tiled(p: vec2<f32>, entries: vec2<u32>) -> f32 {
    var cov = 0.0;
    var at = entries.x;
    while (at < entries.y) {
        let run = ink.groups + STROKE_RUN * list_word(at);
        let listed = list_word(at + 2u);
        let steps = list_word(at + 3u);
        var outside = 0.0;
        if (flat_data(run) == 1.0) {
            let wn = bitcast<i32>(list_word(at + 1u))
                + steps_winding(at + 4u + listed, steps, p.y, STROKE_SEGMENT);
            outside = loop_excess(p, run, at + 4u, listed, wn);
        } else {
            outside = open_excess(p, run, at + 4u, listed);
        }
        cov = max(cov, clamp(0.5 - outside, 0.0, 1.0));
        at += 4u + listed + steps;
    }
    return cov * ink.opacity;
}

// The document's `gradient_at`.
fn stops_at(t: f32) -> vec3<f32> {
    let n = ink.stop_count;
    let first = vec3<f32>(shape_data(1u), shape_data(2u), shape_data(3u));
    let l = 4u * (n - 1u);
    let last = vec3<f32>(shape_data(l + 1u), shape_data(l + 2u), shape_data(l + 3u));
    if (t <= shape_data(0u)) {
        return first;
    }
    if (t >= shape_data(l)) {
        return last;
    }
    for (var k = 1u; k < n; k++) {
        let a = shape_data(4u * (k - 1u));
        let b = shape_data(4u * k);
        if (t >= a && t <= b) {
            var u = 0.0;
            if (b > a) {
                u = (t - a) / (b - a);
            }
            let ca = vec3<f32>(shape_data(4u * k - 3u), shape_data(4u * k - 2u), shape_data(4u * k - 1u));
            let cb = vec3<f32>(shape_data(4u * k + 1u), shape_data(4u * k + 2u), shape_data(4u * k + 3u));
            return ca + u * (cb - ca);
        }
    }
    return last;
}

fn paint_at(p: vec2<f32>) -> vec3<f32> {
    let a = ink.a;
    switch ink.kind {
        case 1u: {
            let d = ink.b - a;
            let dd = d.x * d.x + d.y * d.y;
            var t = 0.0;
            if (dd > 0.0) {
                t = clamp(((p.x - a.x) * d.x + (p.y - a.y) * d.y) / dd, 0.0, 1.0);
            }
            return stops_at(t);
        }
        case 2u: {
            var t = 0.0;
            if (ink.radius > 0.0) {
                t = clamp(length(p - a) / ink.radius, 0.0, 1.0);
            }
            return stops_at(t);
        }
        default: {
            return ink.solid;
        }
    }
}

// The path's coverage at the canvas point `p`: a fill's (`ink.cover` 2) or a
// stroke's.
fn path_cover(p: vec2<f32>) -> f32 {
    let entries = tile_entries(p);
    if (ink.cover == 2u) {
        return fill_tiled(p, entries);
    }
    return stroke_tiled(p, entries);
}
