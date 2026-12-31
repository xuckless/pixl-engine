// effects' `screen`: the light `b` over `a`, the larger of the two above 1.
fn screened_one(a: f32, b: f32) -> f32 {
    let y = max(b, 0.0);
    if (y == 0.0) {
        return a;
    }
    if (a > 1.0 || y > 1.0) {
        return max(a, y);
    }
    return 1.0 - (1.0 - a) * (1.0 - y);
}

fn screened(a: vec3<f32>, b: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(screened_one(a.x, b.x), screened_one(a.y, b.y), screened_one(a.z, b.z));
}

