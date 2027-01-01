// The engine's resampling kernels (`warp.rs`), as the gather template and the
// scene's textures place them: `kernel` 1 Bilinear, 2 CatmullRom, 3 Lanczos3
// (its support).

const GATHER_PI: f32 = 3.14159265358979;
const GATHER_UNPREMULTIPLY_FLOOR: f32 = 1.5259022e-5; // 1 / 65535
const GATHER_EPSILON: f32 = 1.1920929e-7; // f32::EPSILON
const GATHER_WIDEN_ABOVE: f32 = 1.000001; // warp::WIDEN_ABOVE

// `warp::kernel_weight`.
fn gather_weight(kernel: u32, x: f32) -> f32 {
    let a = abs(x);
    switch kernel {
        case 1u: {
            return max(1.0 - a, 0.0);
        }
        case 2u: {
            if (a < 1.0) {
                return 1.5 * a * a * a - 2.5 * a * a + 1.0;
            }
            if (a < 2.0) {
                return -0.5 * a * a * a + 2.5 * a * a - 4.0 * a + 2.0;
            }
            return 0.0;
        }
        default: {
            if (a < 1e-12) {
                return 1.0;
            }
            if (a < 3.0) {
                let px = GATHER_PI * a;
                return 3.0 * sin(px) * sin(px / 3.0) / (px * px);
            }
            return 0.0;
        }
    }
}

fn gather_support(kernel: u32) -> i32 {
    return i32(kernel);
}

// How far a kernel is stretched for a minification.
fn gather_widening(factor: f32) -> f32 {
    if (factor > GATHER_WIDEN_ABOVE) {
        return min(factor, 8.0);
    }
    return 1.0;
}

// Taps either side of the sample under a minification (`warp::reach`).
fn gather_reach(kernel: u32, factor: f32) -> i32 {
    return i32(ceil(f32(gather_support(kernel)) * gather_widening(factor)));
}

// The taps of bilinear stretched by `f` that weigh anything at `s`, the first
// and the count: of `gather_reach`'s, those less than `f` away. A stretch just
// over 1 leaves two or three of its four.
fn gather_tent_taps(s: vec2<f32>, f: vec2<f32>) -> vec4<i32> {
    let first = vec2<i32>(ceil(s - f));
    return vec4<i32>(first, vec2<i32>(floor(s + f)) - first + 1);
}

// The sum of their weights on an axis.
fn gather_tent_sum(s: f32, first: i32, n: i32, f: f32) -> f32 {
    var sum = 0.0;
    for (var t = 0; t < n; t++) {
        sum += gather_weight(1u, (s - f32(first + t)) / f);
    }
    return sum;
}

// One axis's taps (`warp::AxisTaps::fill`): the first index and the count;
// the weights in `w`. Twice, because WGSL has no generic array length: six
// weights hold any kernel that is not stretched (`gather_unit_axis`, which
// stays in registers), 48 the widest stretch (`gather_axis`).
struct GatherAxis {
    first: i32,
    n: i32,
}

fn gather_unit_axis(kernel: u32, s: f32, w: ptr<function, array<f32, 6>>) -> GatherAxis {
    let reach = gather_support(kernel);
    let first = i32(floor(s)) - reach + 1;
    let n = 2 * reach;
    var sum = 0.0;
    for (var t = 0; t < n; t++) {
        let v = gather_weight(kernel, s - f32(first + t));
        (*w)[t] = v;
        sum += v;
    }
    for (var t = 0; t < n; t++) {
        (*w)[t] = select(0.0, (*w)[t] / sum, sum != 0.0);
    }
    return GatherAxis(first, n);
}

fn gather_axis(kernel: u32, s: f32, factor: f32, w: ptr<function, array<f32, 48>>) -> GatherAxis {
    let f = gather_widening(factor);
    let reach = gather_reach(kernel, factor);
    let first = i32(floor(s)) - reach + 1;
    let n = 2 * reach;
    var sum = 0.0;
    for (var t = 0; t < n; t++) {
        let v = gather_weight(kernel, (s - f32(first + t)) / f);
        (*w)[t] = v;
        sum += v;
    }
    for (var t = 0; t < n; t++) {
        (*w)[t] = select(0.0, (*w)[t] / sum, sum != 0.0);
    }
    return GatherAxis(first, n);
}
