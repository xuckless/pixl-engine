//! What a grade's ops measure is the whole picture's, measured once and used
//! by every part of it (pitfalls items 19 and 82).

use pixl_engine::graph::Placement;
use pixl_engine::graph::Rect;
use pixl_engine::graph::cache::RenderCache;

#[path = "common/measured.rs"]
mod measured;

use measured::{H, Subject, W, dehaze, every_part_is_the_whole_cut, exposure, graded, sharpen};

#[test]
fn a_part_is_the_whole_cut_with_the_measure_kept_and_not() {
    every_part_is_the_whole_cut(Placement::Cpu);
}

/// A change after the measuring op, or to its amount, keeps its measurement; a
/// change to what stands under it, or to its patch, measures the whole again.
#[test]
fn only_what_stands_under_a_measure_measures_it_again() {
    let subject = Subject::new(Placement::Cpu);
    let roi = Rect::new(80, 52, 24, 16);
    let all = u64::from(W * H);
    let base = [exposure(0.2), dehaze(0.4, 0.01), sharpen(0.8)];
    for (name, ops, before, kept) in [
        ("the same", base.clone(), 0.1, true),
        (
            "an op after",
            [exposure(0.2), dehaze(0.4, 0.01), sharpen(1.4)],
            0.1,
            true,
        ),
        (
            "its amount",
            [exposure(0.2), dehaze(0.7, 0.01), sharpen(0.8)],
            0.1,
            true,
        ),
        (
            "its patch",
            [exposure(0.2), dehaze(0.4, 0.03), sharpen(0.8)],
            0.1,
            false,
        ),
        (
            "an op before",
            [exposure(0.5), dehaze(0.4, 0.01), sharpen(0.8)],
            0.1,
            false,
        ),
        ("the input", base.clone(), 0.3, false),
    ] {
        let cache = RenderCache::new(1 << 28);
        subject.render(&graded(&base), false, 0.1, None, Some(&cache));
        let node = graded(&ops);
        let (got, asked) = subject.render(&node, false, before, Some(roi), Some(&cache));
        let (want, _) = subject.render(&node, false, before, Some(roi), None);
        assert!(got == want, "{name}");
        let asked = asked.expect("node 2 is made");
        assert_eq!(asked < all, kept, "{name}: {asked} px");
    }
}
