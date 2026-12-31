// `Mix`'s eval: the premultiplied mix of source 0 (under) and source 1 (over)
// by w = opacity · the mask on source 2 when bound: αout = αu + w(αo − αu),
// C = ((1 − w)·αu·Cu + w·αo·Co) / αout. w ≤ 0 is under, w ≥ 1 is over,
// sample for sample.
fn body(i: u32, x: i32, y: i32) {
    var w = backdrop_mix_opacity();
    if (src_desc(2u).bound == 1u) {
        w = w * src_sample(2u, x, y, 0u);
    }
    let cu = src_rgb(0u, x, y);
    let au = src_alpha(0u, x, y);
    if (w <= 0.0) {
        put_rgb(i, cu);
        put_alpha(i, au);
        return;
    }
    let co = src_colour(1u, x, y);
    let ao = src_alpha(1u, x, y);
    if (w >= 1.0) {
        put_rgb(i, co);
        put_alpha(i, ao);
        return;
    }
    let a = au + w * (ao - au);
    put_alpha(i, a);
    if (a <= 0.0) {
        put_rgb(i, cu);
        return;
    }
    put_rgb(i, ((1.0 - w) * au * cu + w * ao * co) / a);
}
