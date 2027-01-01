//! `ChromaKey` and `Keyer` over a few drawn pixels: every stated step of the
//! stack pinned by its value.

#[path = "common/graph.rs"]
mod graph;

use std::sync::Arc;

use graph::*;
use pixl_engine::graph::nodes::motion::chroma_key::ChromaKey;
use pixl_engine::graph::nodes::motion::keyer::{Keyer, KeyerSettings};
use pixl_engine::graph::nodes::motion::mask_stabilise::MaskStabilise;
use pixl_engine::graph::nodes::pixel_source::{
    CallerPixels, PixelAlpha, PixelColour, PixelSamples, PixelSource, SignalRange,
};
use pixl_engine::graph::query::GraphView;
use pixl_engine::graph::{Graph, NodeKind, Op, Resources, Uid, Value};
use pixl_engine::{PixlError, Time};

/// The matte and the colour `kind` makes of one row of linear pixels.
fn keyed(kind: NodeKind, row: &[[f32; 3]]) -> (Vec<f32>, Vec<f32>) {
    let source = NodeKind::PixelSource(PixelSource {
        key: "p".into(),
        colour: PixelColour::WorkingLinear { peak_nits: 203.0 },
        range: SignalRange::Full,
        alpha: PixelAlpha::None,
    });
    let graph = Graph {
        nodes: vec![node(1, source, &[]), node(2, kind, &[("image", 1)])],
        outputs: Vec::new(),
    };
    let mut res = Resources::empty();
    let pixels = CallerPixels {
        width: row.len() as u32,
        height: 1,
        channels: 3,
        samples: PixelSamples::F32(row.concat()),
    };
    res.pixels.insert("p".into(), Arc::new(pixels));
    let Value::Image(image) = GraphView::new(&graph, &res)
        .value(Uid(2), Time::ZERO)
        .unwrap()
    else {
        panic!("no image");
    };
    let alpha = image.alpha.as_ref().unwrap().cpu().unwrap().to_vec();
    (alpha, image.rgb.cpu().unwrap().to_vec())
}

fn close(a: f32, b: f32) {
    assert!((a - b).abs() < 1e-6, "{a} != {b}");
}

#[test]
fn a_chroma_key_is_a_distance_ramp_with_a_despill() {
    let kind = NodeKind::ChromaKey(ChromaKey {
        key: [0.0, 1.0, 0.0],
        tolerance: 0.1,
        softness: 0.2,
    });
    // The key, far red, green spill, and half way up the ramp.
    let (alpha, rgb) = keyed(
        kind,
        &[
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.2, 1.0, 0.1],
            [0.0, 0.8, 0.0],
        ],
    );
    close(alpha[0], 0.0);
    close(alpha[1], 1.0);
    close(alpha[3], 0.5);
    // Green is pulled to the larger other channel on the key, not far off it.
    close(rgb[1], 0.0);
    close(rgb[3], 1.0);
    close(rgb[4], 0.0);
    assert!(rgb[7] < 1.0 && rgb[7] > 0.2, "spill {}", rgb[7]);
    close(rgb[7], 0.2 + 0.8 * alpha[2]);
    close(rgb[6], 0.2);
    close(rgb[8], 0.1);
}

fn plain() -> KeyerSettings {
    KeyerSettings {
        key_colour: [0.0, 1.0, 0.0],
        tolerance: 0.1,
        softness: 0.4,
        spill_suppression: 0.0,
        edge_cleanup: 0.0,
        light_wrap: None,
        grain_sigma: 0.0,
        seed: 7,
    }
}

fn keyer(settings: KeyerSettings, row: &[[f32; 3]]) -> (Vec<f32>, Vec<f32>) {
    keyed(NodeKind::Keyer(Keyer { settings }), row)
}

#[test]
fn a_keyer_clears_its_key_and_keeps_a_far_colour() {
    let (alpha, _) = keyer(plain(), &[[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]]);
    assert_eq!(alpha, [0.0, 1.0]);
}

/// Two pixels the same distance from the key: the one with more green over
/// its other channels loses more alpha.
#[test]
fn spill_suppression_cuts_alpha_and_pulls_the_key_channel_down() {
    let row = [[0.0, 1.0 - 0.447_213_6, 0.0], [0.4, 0.8, 0.0]];
    let soft = KeyerSettings {
        softness: 0.5,
        ..plain()
    };
    let (clean, _) = keyer(soft.clone(), &row);
    close(clean[0], clean[1]);
    let full = KeyerSettings {
        spill_suppression: 1.0,
        ..soft
    };
    let (cut, _) = keyer(full, &row);
    assert!(cut[0] < cut[1] && cut[0] < clean[0], "{cut:?} {clean:?}");

    let spill = [[0.2, 0.8, 0.2]];
    assert_eq!(keyer(plain(), &spill).1[1], 0.8);
    let pulled = KeyerSettings {
        spill_suppression: 1.0,
        ..plain()
    };
    let (_, rgb) = keyer(pulled, &spill);
    assert!(rgb[1] < 0.8, "{}", rgb[1]);
    assert_eq!((rgb[0], rgb[2]), (0.2, 0.2));
}

#[test]
fn edge_cleanup_erodes_the_inside_of_an_edge_to_its_mean() {
    let row = [
        [1.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
    ];
    assert_eq!(keyer(plain(), &row).0, [1.0, 1.0, 0.0, 0.0]);
    let cleaned = KeyerSettings {
        edge_cleanup: 1.0,
        ..plain()
    };
    close(keyer(cleaned, &row).0[1], 2.0 / 3.0);
}

#[test]
fn light_wrap_and_grain_touch_only_the_soft_pixels() {
    let row = [[0.2, 0.8, 0.2], [0.3, 0.7, 0.3], [1.0, 0.0, 0.0]];
    let none = keyer(plain(), &row);

    let wrapped = KeyerSettings {
        light_wrap: Some(([1.0, 0.0, 0.0], 1.0)),
        ..plain()
    };
    let (_, rgb) = keyer(wrapped, &row);
    assert!(rgb[0] > none.1[0] && rgb[1] < none.1[1]);
    assert_eq!(rgb[6..9], none.1[6..9]);

    let grain = |seed| KeyerSettings {
        grain_sigma: 0.05,
        seed,
        ..plain()
    };
    let grained = keyer(grain(7), &row);
    assert_eq!(grained, keyer(grain(7), &row), "a seed's grain");
    assert_ne!(grained.1, keyer(grain(8), &row).1);
    assert_ne!(grained.1, none.1);
    assert_eq!(grained.1[6..9], none.1[6..9]);
    let named = KeyerSettings {
        seed: 99,
        ..plain()
    };
    assert_eq!(keyer(named, &row), none, "no sigma, no grain");
}

#[test]
fn a_key_or_a_hold_is_refused_by_field() {
    let chroma = ChromaKey {
        key: [0.0, 1.0, 0.0],
        tolerance: 0.1,
        softness: 0.0,
    };
    let spill = KeyerSettings {
        spill_suppression: 2.0,
        ..plain()
    };
    let tolerance = KeyerSettings {
        tolerance: -0.1,
        ..plain()
    };
    let hold = MaskStabilise {
        frames: 2,
        step: Time {
            ticks: 1,
            timescale: 1,
        },
        search: 2,
        flow_block: 4,
        blend: 1.5,
    };
    for (refused, want) in [
        (chroma.validate(), "softness"),
        (Keyer { settings: spill }.validate(), "spill_suppression"),
        (
            Keyer {
                settings: tolerance,
            }
            .validate(),
            "tolerance",
        ),
        (hold.validate(), "blend"),
    ] {
        match refused {
            Err(PixlError::InvalidRequest { field, .. }) => assert_eq!(field, want),
            other => panic!("{want}: {other:?}"),
        }
    }
}
