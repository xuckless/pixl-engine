// `clipfx::TemporalDenoise`: the current frame (source 0) pulled toward the
// previous (source 1) where they nearly agree; the current's alpha.
fn body(i: u32, x: i32, y: i32) {
    for (var c = 0u; c < out_desc().ch; c++) {
        let now = src_sample(0u, x, y, c);
        let was = src_sample(1u, x, y, c);
        let d = now - was;
        put(i, c, now + (was - now) * temporal_denoise_strength() * exp(-(d * d) / temporal_denoise_variance()));
    }
    put_alpha(i, src_alpha(0u, x, y));
}
