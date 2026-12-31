
// A caller's frame (`GpuFrame`, interleaved f16 pairs or f32 words, RGB or
// RGBA, over the output's rectangle, `row` pixels from one line to the next)
// into colour then alpha. f16 → f32 is
// exact.
fn frame_sample(k: u32) -> f32 {
    if (frame_ingest_f16() == 1u) {
        let pair = unpack2x16float(src0[k / 2u]);
        return select(pair.x, pair.y, (k & 1u) == 1u);
    }
    return bitcast<f32>(src0[k]);
}

fn body(i: u32, x: i32, y: i32) {
    let ch = frame_ingest_channels();
    let d = out_desc();
    let o = (u32(y - d.y) * frame_ingest_row() + u32(x - d.x)) * ch;
    put_rgb(i, vec3<f32>(frame_sample(o), frame_sample(o + 1u), frame_sample(o + 2u)));
    if (ch == 4u) {
        put_alpha(i, frame_sample(o + 3u));
    }
}
