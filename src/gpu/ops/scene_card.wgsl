// The render pass that finds which triangle is at a sample (`card.rs`): three
// vertices a record of `words` (`scene_records.wgsl`), drawn with the view
// shifted so that the sample at `p[1..3]` inside a pixel falls on the pixel's
// centre, into a target a pixel wider on every side than the view. It writes
// `0x40000001 + record`, 0 being none: a normal f32, so the word survives
// being read as one. The kernel decides coverage, depth and colour itself.
//
// `p`: the records' first word; the sample's offset, x and y; the target's
// width and height; 1 in perspective; the depth's two (`DeviceCard::z`).

@group(0) @binding(0) var<storage, read> p: array<u32>;
@group(0) @binding(1) var<storage, read> words: array<u32>;

struct Corner {
    @builtin(position) at: vec4<f32>,
    @location(0) @interpolate(flat) number: u32,
}

@vertex
fn corner(@builtin(vertex_index) v: u32) -> Corner {
    let n = v / 3u;
    let c = v % 3u;
    let r = p[0] + 31u * n;
    // Not drawn: its three corners are one point, which covers nothing.
    if ((words[r + 1u] & 4u) != 0u) {
        return Corner(vec4<f32>(0.0, 0.0, 0.0, 1.0), 0u);
    }
    let at = r + 19u + 4u * c;
    // Past the guard pixel, the sample on the centre.
    let x = bitcast<f32>(words[at]) - bitcast<f32>(p[1]) + 1.5;
    let y = bitcast<f32>(words[at + 2u]) - bitcast<f32>(p[2]) + 1.5;
    let ndc = vec2<f32>(
        x / bitcast<f32>(p[3]) * 2.0 - 1.0,
        1.0 - y / bitcast<f32>(p[4]) * 2.0,
    );
    let depth = bitcast<f32>(words[r + 5u + c]);
    let w = select(1.0, depth, p[5] == 1u);
    let z = bitcast<f32>(p[6]) + bitcast<f32>(p[7]) * depth;
    return Corner(vec4<f32>(ndc * w, z, w), 0x40000001u + n);
}

@fragment
fn write_number(@location(0) @interpolate(flat) number: u32) -> @location(0) u32 {
    return number;
}
