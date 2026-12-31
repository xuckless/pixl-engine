// A 3 × 3 matrix on each pixel (WhiteBalance, ChannelMixer, GainBalance).
fn channel_matrix(i: u32) {
    let c = pixel;
    pixel = vec3<f32>(weighed(c, channel_matrix_m(0u)), weighed(c, channel_matrix_m(1u)), weighed(c, channel_matrix_m(2u)));
}
