//! On the CPU a `Still` that one `Place` alone reads is not made: the place
//! converts its codes a row at a time. With the `Still` an output as well it is
//! made: that picture placed is the expected value.

use std::sync::Arc;

use pixl_engine::graph::nodes::place::Place;
use pixl_engine::graph::nodes::still::Still;
use pixl_engine::graph::nodes::transform3::Transform3;
use pixl_engine::graph::{
    Graph, Input, Node, NodeKind, Output, Placement, Rect, RenderCache, RenderRequest, RenderSpan,
    Resources, Uid, Value, render,
};
use pixl_engine::*;

const ROWS: &str = "read by its reader, a row at a time";

fn node(uid: u128, kind: NodeKind, inputs: &[(&str, u128)]) -> Node {
    Node {
        uid: Uid(uid),
        name: String::new(),
        kind: kind.into(),
        curves: Vec::new(),
        inputs: inputs
            .iter()
            .map(|&(port, from)| Input {
                port: port.into(),
                from: Uid(from),
            })
            .collect(),
    }
}

/// An sRGB picture of 67 × 45 codes, no two neighbours alike.
fn picture(channels: u8) -> Arc<Image> {
    let (width, height) = (67u32, 45u32);
    let len = (width * height) as usize * usize::from(channels);
    Arc::new(Image {
        width,
        height,
        channels,
        depth: Depth::Eight,
        data: (0..len).map(|i| (i * 89 % 256) as u8).collect(),
        meta: Meta {
            cicp: Some(Cicp::SRGB),
            ..Meta::default()
        },
    })
}

/// The bits of the picture placed (node 3) by `scale` and `turn` degrees, and
/// what the `Still` (node 1) reported. With `made` the `Still` is an output too.
fn placed(
    image: &Arc<Image>,
    (scale, turn): ([f64; 2], f64),
    resampler: Resampler,
    roi: Option<Rect>,
    threads: u32,
    made: bool,
    cache: Option<Arc<RenderCache>>,
) -> (Vec<u32>, Option<String>) {
    let transform = Transform3 {
        translate: [40.25, 31.5, 0.0],
        rotate: [0.0, 0.0, turn],
        scale: [scale[0], scale[1], 1.0],
        anchor: [33.5, 22.5, 0.0],
    };
    let mut outputs = vec![Output {
        name: "out".into(),
        from: Uid(3),
    }];
    outputs.extend(made.then(|| Output {
        name: "still".into(),
        from: Uid(1),
    }));
    let mut resources = Resources::empty();
    resources.stills.insert("p".into(), image.clone());
    let graph = Graph {
        nodes: vec![
            node(1, NodeKind::Still(Still { key: "p".into() }), &[]),
            node(2, NodeKind::Transform3(transform), &[]),
            node(
                3,
                NodeKind::Place(Place { resampler }),
                &[("image", 1), ("transform", 2)],
            ),
        ],
        outputs,
    };
    let report = render(RenderRequest {
        graph: graph.into(),
        outputs: ["out", "still"][..1 + usize::from(made)]
            .iter()
            .map(|&n| n.into())
            .collect(),
        at: Time::ZERO,
        span: RenderSpan::Instant,
        roi,
        scale: Rational { num: 1, den: 1 },
        placement: Placement::Cpu,
        threads: Threads::Scoped(threads),
        limits: None,
        cancel: None,
        cache,
        resources,
    })
    .unwrap();
    let Value::Image(out) = &report.outputs[0].1 else {
        panic!("no picture");
    };
    let planes = [Some(&out.rgb), out.alpha.as_ref()];
    let bits = planes.into_iter().flatten();
    let bits = bits.flat_map(|p| p.cpu().unwrap().iter().map(|v| v.to_bits()));
    let said = report.nodes.iter().find(|n| n.uid == Uid(1));
    (bits.collect(), said.and_then(|n| n.detail.clone()))
}

/// Scales, flips and quarter turns, whole and a region, every kernel, on 1 and
/// 7 threads: grey and RGB are read by rows, a picture with alpha is made, and
/// each has the bits of the picture made first.
#[test]
fn a_picture_read_by_rows_is_the_picture_made_then_placed() {
    let maps = [
        ([0.26, 0.26], 0.0),
        ([1.7, -0.4], 0.0),
        ([-0.31, 0.9], 0.0),
        ([0.26, 0.26], 90.0),
        ([-1.3, 0.5], 270.0),
    ];
    let region = Rect::new(35, 28, 9, 7);
    for channels in [1, 3, 4] {
        let image = picture(channels);
        for map in maps {
            for resampler in [
                Resampler::Bilinear,
                Resampler::CatmullRom,
                Resampler::Lanczos3,
            ] {
                for roi in [None, Some(region)] {
                    let what = format!("{channels} channels, {map:?}, {resampler:?}, {roi:?}");
                    let (want, said) = placed(&image, map, resampler, roi, 1, true, None);
                    assert_ne!(said.as_deref(), Some(ROWS), "{what}");
                    for threads in [1, 7] {
                        let (got, said) =
                            placed(&image, map, resampler, roi, threads, false, None);
                        assert_eq!(got, want, "{what}, {threads} threads");
                        if channels != 4 {
                            assert_eq!(said.as_deref(), Some(ROWS), "{what}");
                        }
                    }
                }
            }
        }
    }
}

/// A zoom with a cache reads the codes at every scale, keeps no picture of the
/// `Still`, and reads the one a render that had it as an output kept.
#[test]
fn a_zoom_with_a_cache_reads_the_codes_or_the_kept_picture() {
    let image = picture(3);
    let run = |scale: f64, made, cache| {
        let map = ([scale, scale], 0.0);
        placed(&image, map, Resampler::Lanczos3, None, 2, made, cache)
    };
    let cache = RenderCache::new(1 << 24);
    for scale in [0.25, 0.5, 2.0, 0.3] {
        let (got, said) = run(scale, false, Some(cache.clone()));
        assert_eq!(got, run(scale, true, None).0, "{scale}");
        assert_eq!(said.as_deref(), Some(ROWS), "{scale}");
    }
    run(0.25, true, Some(cache.clone()));
    let (got, said) = run(0.4, false, Some(cache));
    assert_eq!(got, run(0.4, true, None).0);
    assert_ne!(said.as_deref(), Some(ROWS));
}
