//! `Sprites` is `Place` then `Composite` (Normal, the sprite's opacity) of
//! each sprite in turn, bit for bit: the chain is the expected value.

use std::sync::Arc;

use pixl_engine::graph::nodes::comp::matrix4::Matrix4;
use pixl_engine::graph::nodes::composite::Composite;
use pixl_engine::graph::nodes::crop::Crop;
use pixl_engine::graph::nodes::pixel_source::{
    CallerPixels, PixelAlpha, PixelColour, PixelSamples, PixelSource, SignalRange,
};
use pixl_engine::graph::nodes::place::Place;
use pixl_engine::graph::nodes::solid::Solid;
use pixl_engine::graph::nodes::sprites::{Sprite, Sprites};
use pixl_engine::graph::{
    ColourState, Graph, Input, Node, NodeKind, Output, Placement, Rect, Referred, RenderRequest,
    RenderSpan, Resources, Uid, Value, render,
};
use pixl_engine::{Blend, BlendMode, GradeSpace, PixlError, Rational, Resampler, Threads, Time};

const CANVAS: [u32; 2] = [64, 48];
const ATLAS: [u32; 2] = [32, 24];
/// The atlas cell read as a picture of its own by the identity part.
const CELL: Rect = Rect {
    x: 8,
    y: 6,
    width: 16,
    height: 12,
};
/// The nodes of the pictures.
const ATLAS_NODE: u128 = 1;
const GREY_NODE: u128 = 2;
const UNDER_NODE: u128 = 3;
const CELL_NODE: u128 = 4;
const OUT: u128 = 900;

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

/// A pattern with clear, part clear and opaque pixels.
fn atlas(x: u32, y: u32) -> [f32; 4] {
    [
        ((x * 7 + y * 3) % 13) as f32 / 13.0,
        ((x * 5 + y * 11) % 17) as f32 / 17.0,
        ((x + y * 2) % 7) as f32 / 7.0,
        ((x + 2 * y) % 5) as f32 / 4.0,
    ]
}

fn picture(rect: Rect, channels: u8, of: impl Fn(u32, u32) -> [f32; 4]) -> Arc<CallerPixels> {
    let mut samples = Vec::new();
    for y in 0..rect.height {
        for x in 0..rect.width {
            let px = of(x + rect.x as u32, y + rect.y as u32);
            samples.extend_from_slice(&px[..usize::from(channels)]);
        }
    }
    Arc::new(CallerPixels {
        width: rect.width,
        height: rect.height,
        channels,
        samples: PixelSamples::F32(samples),
    })
}

fn sources() -> (Vec<Node>, Resources) {
    let mut resources = Resources::empty();
    let whole = |[w, h]: [u32; 2]| Rect::new(0, 0, w, h);
    let pictures = [
        (ATLAS_NODE, "atlas", 4, whole(ATLAS), PixelAlpha::Straight),
        (GREY_NODE, "grey", 1, whole([12, 10]), PixelAlpha::None),
        (UNDER_NODE, "under", 3, whole(CANVAS), PixelAlpha::None),
        (CELL_NODE, "cell", 4, CELL, PixelAlpha::Straight),
    ];
    let mut nodes = Vec::new();
    for (uid, key, channels, rect, alpha) in pictures {
        resources
            .pixels
            .insert(key.into(), picture(rect, channels, atlas));
        let kind = NodeKind::PixelSource(PixelSource {
            key: key.into(),
            colour: PixelColour::WorkingLinear { peak_nits: 203.0 },
            range: SignalRange::Full,
            alpha,
        });
        nodes.push(node(uid, kind, &[]));
    }
    (nodes, resources)
}

fn sprite(picture: u32, part: Option<Rect>, transform: [f64; 6], opacity: f32) -> Sprite {
    Sprite {
        picture,
        part,
        transform,
        opacity,
    }
}

/// Every sort of placement. The transforms with a part invert exactly (their
/// determinants are powers of two), so the chain's matrix, which moves the
/// part's corner by the transform itself, samples at the very same points.
fn rows() -> Vec<Sprite> {
    let part = |x, y, w, h| Some(Rect::new(x, y, w, h));
    vec![
        sprite(0, None, [1.0, 0.0, 0.0, 1.0, 0.0, 0.0], 1.0),
        sprite(0, None, [1.0, 0.0, 0.0, 1.0, 40.0, 30.0], 0.75),
        sprite(0, part(4, 2, 12, 10), [1.0, 0.0, 0.0, 1.0, 10.0, 8.0], 1.0),
        sprite(0, part(8, 6, 16, 12), [2.0, 0.0, 0.0, 2.0, -10.0, 4.0], 0.5),
        sprite(0, part(4, 4, 8, 8), [0.5, 0.5, -0.5, 0.5, 30.0, 10.0], 0.9),
        sprite(1, None, [-1.0, 0.0, 0.0, 1.0, 50.0, 2.0], 0.6),
        sprite(0, None, [0.8, 0.6, -0.6, 0.8, 20.25, 5.5], 1.0),
        sprite(0, None, [1.0, 0.0, 0.5, 1.0, 10.25, 20.5], 0.3),
        sprite(0, None, [1.0, 0.0, 0.0, 1.0, 200.0, 200.0], 1.0),
        sprite(1, None, [1.0, 0.0, 0.0, 1.0, 3.0, 3.0], 0.0),
    ]
}

fn sprites_node(resampler: Resampler, sprites: Vec<Sprite>, under: bool) -> Node {
    let kind = NodeKind::Sprites(Sprites {
        width: CANVAS[0],
        height: CANVAS[1],
        resampler,
        sprites,
    });
    let mut inputs = vec![("pictures", ATLAS_NODE), ("pictures", GREY_NODE)];
    if under {
        inputs.push(("under", UNDER_NODE));
    }
    node(OUT, kind, &inputs)
}

/// The same picture as a `Place` and a `Composite` a sprite, over `under` or a
/// clear canvas. A part is a `Crop` first, and its corner is then moved to
/// (0, 0) by the matrix; at the identity it is the cell's own picture, which
/// the test made itself.
fn chain(resampler: Resampler, sprites: &[Sprite], under: bool) -> (Vec<Node>, u128) {
    let mut nodes = Vec::new();
    let mut top = UNDER_NODE;
    if !under {
        top = 5;
        let clear = NodeKind::Solid(Solid {
            rect: Rect::new(0, 0, CANVAS[0], CANVAS[1]),
            rgb: [0.0; 3],
            alpha: 0.0,
            colour: ColourState {
                headroom_nits: None,
                referred: Referred::Display,
                unbounded: false,
            },
        });
        nodes.push(node(top, clear, &[]));
    }
    for (k, s) in (0..).zip(sprites) {
        let [a, b, c, d, mut e, mut f] = s.transform;
        let mut from = [ATLAS_NODE, GREY_NODE][s.picture as usize];
        match s.part {
            Some(part) if s.transform == [1.0, 0.0, 0.0, 1.0, 0.0, 0.0] => {
                assert_eq!(part, CELL);
                from = CELL_NODE;
            }
            Some(part) => {
                let cut = NodeKind::Crop(Crop { rect: part });
                nodes.push(node(400 + k, cut, &[("image", from)]));
                from = 400 + k;
                let (x, y) = (part.x as f64, part.y as f64);
                (e, f) = (e - a * x - c * y, f - b * x - d * y);
            }
            None => {}
        }
        let matrix = NodeKind::Matrix4(Matrix4 {
            matrix: [
                a, b, 0.0, 0.0, c, d, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, e, f, 0.0, 1.0,
            ],
        });
        nodes.push(node(100 + k, matrix, &[]));
        let place = NodeKind::Place(Place { resampler });
        nodes.push(node(
            200 + k,
            place,
            &[("image", from), ("transform", 100 + k)],
        ));
        let over = NodeKind::Composite(Composite {
            blend: Blend {
                mode: BlendMode::Normal,
                space: GradeSpace::LinearWorking,
            },
            opacity: s.opacity,
        });
        nodes.push(node(300 + k, over, &[("under", top), ("over", 200 + k)]));
        top = 300 + k;
    }
    (nodes, top)
}

/// Node `out` on `roi`: its colour and alpha as bits.
fn drawn(
    extra: Vec<Node>,
    out: u128,
    roi: Rect,
    scale: Rational,
    threads: u32,
) -> Result<(Vec<u32>, Vec<u32>), PixlError> {
    let (mut nodes, resources) = sources();
    nodes.extend(extra);
    let report = render(RenderRequest {
        graph: Arc::new(Graph {
            nodes,
            outputs: vec![Output {
                name: "out".into(),
                from: Uid(out),
            }],
        }),
        outputs: vec!["out".into()],
        at: Time::ZERO,
        span: RenderSpan::Instant,
        roi: Some(roi),
        scale,
        placement: Placement::Cpu,
        threads: Threads::Scoped(threads),
        limits: None,
        cancel: None,
        cache: None,
        resources,
    })?;
    let Value::Image(img) = &report.outputs[0].1 else {
        panic!("an image");
    };
    let bits = |p: &pixl_engine::graph::Pixels| -> Vec<u32> {
        let samples = p.cpu().expect("on the host");
        samples.iter().map(|v| v.to_bits()).collect()
    };
    Ok((
        bits(&img.rgb),
        bits(img.alpha.as_ref().expect("an alpha plane")),
    ))
}

#[test]
fn sprites_are_places_and_composites() {
    let whole = |n| Rect::new(0, 0, CANVAS[0] / n, CANVAS[1] / n);
    // The scale's denominator, the region, and the threads.
    let renders = [
        (1, whole(1), 1),
        (1, Rect::new(13, 7, 29, 31), 7),
        (2, whole(2), 3),
        (2, Rect::new(5, 3, 17, 11), 1),
    ];
    let identity_part = sprite(0, Some(CELL), [1.0, 0.0, 0.0, 1.0, 0.0, 0.0], 0.7);
    for resampler in [
        Resampler::Nearest,
        Resampler::Bilinear,
        Resampler::CatmullRom,
        Resampler::Lanczos3,
    ] {
        for under in [false, true] {
            for (den, roi, threads) in renders {
                let mut sprites = rows();
                // The cell's own picture is not the atlas's resized and cut.
                if den == 1 {
                    sprites.push(identity_part.clone());
                }
                let scale = Rational { num: 1, den };
                let (nodes, top) = chain(resampler, &sprites, under);
                let want = drawn(nodes, top, roi, scale, 2).expect("renders");
                let one = vec![sprites_node(resampler, sprites, under)];
                let got = drawn(one, OUT, roi, scale, threads).expect("renders");
                assert!(
                    got == want,
                    "{resampler:?} under {under} 1/{den} {roi:?} {threads} threads"
                );
            }
        }
    }
}

#[test]
fn refusals_name_their_field() {
    let plain = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0];
    let bilinear = Resampler::Bilinear;
    let cases = [
        (
            bilinear,
            vec![sprite(2, None, plain, 1.0)],
            "sprites[0].picture",
        ),
        (
            bilinear,
            vec![sprite(0, None, [f64::NAN, 0.0, 0.0, 1.0, 0.0, 0.0], 1.0)],
            "sprites[0].transform",
        ),
        (
            bilinear,
            vec![sprite(0, None, [1.0, 1.0, 1.0, 1.0, 0.0, 0.0], 1.0)],
            "sprites[0].transform",
        ),
        (
            bilinear,
            vec![sprite(0, None, plain, 1.5)],
            "sprites[0].opacity",
        ),
        (Resampler::Ai, Vec::new(), "resampler"),
        // Colour laid on grey: the first drawn sprite's picture is grey.
        (
            bilinear,
            vec![sprite(1, None, plain, 1.0), sprite(0, None, plain, 1.0)],
            "sprites[1].picture",
        ),
    ];
    for (resampler, sprites, want) in cases {
        let one = vec![sprites_node(resampler, sprites, false)];
        let whole = Rect::new(0, 0, CANVAS[0], CANVAS[1]);
        match drawn(one, OUT, whole, Rational { num: 1, den: 1 }, 1) {
            Err(PixlError::InvalidRequest { field, .. }) => {
                assert!(field.ends_with(want), "{field} for {want}");
            }
            other => panic!("{want}: {other:?}"),
        }
    }
}
