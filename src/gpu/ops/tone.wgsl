
// grade_run's `apply_tone`, or `apply_tone_on_base` with the base's plane in
// the scratch at `base` (Pass 118b) when `base_on` is 1.
fn tone(i: u32) {
    let c = pixel;
    var l = dot(tone_luma(), c);
    if (tone_base_on() == 1u) {
        l = planes[tone_base() + i];
    }
    let w_blacks = 1.0 - ramp(TONE_BLACKS_LO, TONE_BLACKS_HI, l);
    let w_shadows = 1.0 - ramp(TONE_SHADOWS_LO, TONE_SHADOWS_HI, l);
    let w_highlights = ramp(TONE_HIGHLIGHTS_LO, TONE_HIGHLIGHTS_HI, l);
    let w_whites = ramp(TONE_WHITES_LO, TONE_WHITES_HI, l);
    let delta = TONE_MIDS_SCALE * (tone_shadows() * w_shadows + tone_highlights() * w_highlights)
        + TONE_ENDS_SCALE * (tone_blacks() * w_blacks + tone_whites() * w_whites);
    pixel = c + vec3<f32>(delta, delta, delta);
}
