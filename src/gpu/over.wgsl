// Source-over through a blend, shared by the composite, the stamps and the paths:
// αout = s + αb(1 − s); C = (s(1 − αb)·Cs + s·αb·B + (1 − s)·αb·Cu) / αout, B
// the blend of under and over in the blend's space (an analytic move in, the
// formula, the move out; inputs clamped to 0..=1 for a display-range mode in
// an encoded space). Where s ≤ 0 under is kept, alpha and all. Returns the
// colour and the alpha.

// `Dissolve`'s fraction of the pixel's place in the frame (`dissolve_fraction`),
// (px, py) from the frame's corner.
fn dissolved(px: u32, py: u32, width: u32) -> f32 {
    let at = add64(mul_wide(py, width), vec2<u32>(px, 0u));
    let z = mix64(add64(at, vec2<u32>(0x7f4a7c15u, 0x9e3779b9u)));
    return f32(z.y >> 8u) / 16777216.0;
}

fn clamped(c: vec3<f32>, on: u32) -> vec3<f32> {
    if (on == 1u) {
        return clamp(c, vec3<f32>(0.0, 0.0, 0.0), vec3<f32>(1.0, 1.0, 1.0));
    }
    return c;
}

fn source_over(cu: vec3<f32>, ab: f32, cs: vec3<f32>, s: f32, mode: u32, clamp_inputs: u32, enter: u32, leave: u32) -> vec4<f32> {
    if (s <= 0.0) {
        return vec4<f32>(cu, ab);
    }
    // Normal (and Dissolve) at 1 is `cs` over anything: the formula's value,
    // stated so that a run which skips what a layer hides has its bits.
    if (s == 1.0 && mode < 2u) {
        return vec4<f32>(cs, 1.0);
    }
    let a_out = s + ab * (1.0 - s);
    if (a_out <= 0.0) {
        return vec4<f32>(cu, a_out);
    }
    var b = cs;
    if (BLENDS && mode != 0u && mode != 1u) {
        b = move_through(blend_rgb(mode, clamped(move_through(cu, enter), clamp_inputs), clamped(move_through(cs, enter), clamp_inputs)), leave);
    }
    // Metal's compiler would take a `b` it knows to be `cs` and sum in another order
    // (item 83): the build without the formulas has to give the others' bits.
    b = vec3<f32>(opaque(b.x), opaque(b.y), opaque(b.z));
    return vec4<f32>((s * (1.0 - ab) * cs + s * ab * b + (1.0 - s) * ab * cu) / a_out, a_out);
}
