// `scene_card.wgsl`'s pass of four samples at once: apart, since a device may
// have no fragment that runs once a sample (`card::takes_four`).

struct SeenHalves {
    @location(0) number: vec2<u32>,
    @builtin(frag_depth) depth: f32,
}

// Four samples at once, a run a sample: each tests its own at the pattern's
// place and keeps its own depth.
@fragment
fn nearest_tested_several(in: Corner, @builtin(sample_index) s: u32) -> SeenHalves {
    let o = vec2<f32>(bitcast<f32>(p[13u + 2u * s]), bitcast<f32>(p[14u + 2u * s]));
    return SeenHalves(halves(SCENE_ID + in.record), tested(in.record, in.at.xy, o));
}
