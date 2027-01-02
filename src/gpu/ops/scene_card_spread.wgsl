// After the multisampled card pass (`card.rs`): what its four samples found,
// laid into the four planes the kernel reads, a plane a sample in the
// pattern's order (`RotatedGrid4`'s places are the standard positions'). `p` is
// the card pass's words (`scene_card.wgsl`): from word 9 the planes' first
// word in `ids`, the words a row and the words a plane.

@group(0) @binding(0) var<storage, read> p: array<u32>;
@group(0) @binding(1) var seen: texture_multisampled_2d<u32>;
@group(0) @binding(2) var<storage, read_write> ids: array<u32>;

@compute @workgroup_size(8, 8)
fn spread(@builtin(global_invocation_id) at: vec3<u32>) {
    let size = textureDimensions(seen);
    if (any(at.xy >= size)) {
        return;
    }
    for (var s = 0u; s < 4u; s++) {
        let half_words = textureLoad(seen, vec2<i32>(at.xy), i32(s)).xy;
        ids[p[9] + s * p[11] + at.y * p[10] + at.x] = half_words.x | (half_words.y << 16u);
    }
}
