//! S4's gate: a document, a comp and a timeline on the graph hold the CPU's
//! contracts: the same at any thread count, and a region is the full render
//! cut.

#[path = "documents/cases.rs"]
mod cases;
#[path = "common/font.rs"]
mod font;

use cases::{Case, SIZE, cases, resources};
use pixl_engine::Rational;
use pixl_engine::graph::{ImageValue, Placement, Rect, RenderRequest, RenderSpan, Value, render};
use std::sync::Arc;

fn drawn(case: &Case, roi: Option<Rect>, threads: u32) -> Arc<ImageValue> {
    let report = render(RenderRequest {
        graph: case.graph.clone().into(),
        outputs: vec![case.output.into()],
        at: case.at,
        span: RenderSpan::Instant,
        roi,
        scale: Rational { num: 1, den: 1 },
        placement: Placement::Cpu,
        threads: pixl_engine::Threads::Scoped(threads),
        limits: None,
        cancel: None,
        cache: None,
        resources: resources(),
    })
    .unwrap_or_else(|e| panic!("{}: {e}", case.name));
    match report.outputs.into_iter().next() {
        Some((_, Value::Image(image))) => image,
        other => panic!("{}: not an image: {other:?}", case.name),
    }
}

/// The bits of every sample inside `r`: colour, then alpha (1 where the
/// image carries none).
fn bits(image: &ImageValue, r: Rect) -> Vec<u32> {
    let rgb = image.rgb.cpu().expect("a CPU render");
    let alpha = image.alpha.as_ref().map(|a| a.cpu().expect("a CPU render"));
    let ch = usize::from(image.channels);
    (r.y..r.bottom())
        .flat_map(|y| (r.x..r.right()).map(move |x| (x, y)))
        .flat_map(|(x, y)| {
            let i = (y - image.rect.y) as usize * image.rect.width as usize
                + (x - image.rect.x) as usize;
            rgb[i * ch..(i + 1) * ch]
                .iter()
                .copied()
                .chain([alpha.map_or(1.0, |a| a[i])])
                .map(f32::to_bits)
                .collect::<Vec<u32>>()
        })
        .collect()
}

#[test]
fn every_layer_comp_and_timeline_is_the_same_on_any_threads_and_by_region() {
    let whole = Rect::new(0, 0, SIZE[0], SIZE[1]);
    let region = Rect::new(29, 13, 41, 30);
    let mut wrong = Vec::new();
    for case in cases() {
        let one = drawn(&case, None, 1);
        assert_eq!(one.rect, whole, "{}", case.name);
        let full = bits(&one, whole);
        if full.as_chunks::<4>().0.iter().all(|p| *p == full[..4]) {
            wrong.push(format!("{}: one flat sample", case.name));
        }
        if bits(&drawn(&case, None, 8), whole) != full {
            wrong.push(format!("{}: threads changed a sample", case.name));
        }
        let part = drawn(&case, Some(region), 3);
        if bits(&part, region) != bits(&one, region) {
            wrong.push(format!("{}: a region is not the render cut", case.name));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}
