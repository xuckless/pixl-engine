// Double-single arithmetic: a value as an f32 pair `hi + lo`, about 48 bits.
// Each module that includes this has an `opaque()` of its own (item 83).

// `a + b` as hi and its rounding error (Knuth).
fn two_sum(a: f32, b: f32) -> vec2<f32> {
    let s = opaque(a + b);
    let bb = opaque(s - a);
    let av = opaque(s - bb);
    let ea = opaque(a - av);
    let eb = opaque(b - bb);
    return vec2<f32>(s, ea + eb);
}

// `a + b` when |a| ≥ |b|.
fn quick_two_sum(a: f32, b: f32) -> vec2<f32> {
    let s = opaque(a + b);
    let t = opaque(s - a);
    return vec2<f32>(s, b - t);
}

fn ds_add(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    let s = two_sum(a.x, b.x);
    let t = two_sum(a.y, b.y);
    let u = quick_two_sum(s.x, s.y + t.x);
    return quick_two_sum(u.x, u.y + t.y);
}

fn ds_mul(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    let hi = opaque(a.x * b.x);
    let err = fma(a.x, b.x, -hi);
    return quick_two_sum(hi, err + (a.x * b.y + a.y * b.x));
}

// `a / b`: the f32 quotient, then what it leaves over.
fn ds_div(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    let hi = opaque(a.x / b.x);
    let rest = ds_add(a, -ds_mul(b, vec2<f32>(hi, 0.0)));
    return quick_two_sum(hi, rest.x / b.x);
}
