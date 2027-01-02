//! `AlignTranslation`, `MergeHdr`, `FocusStack` and `FrameUse` over drawn
//! pictures. The kernels' own values are in `src/multi.rs`.

#[path = "common/graph.rs"]
mod graph;

use std::sync::Arc;

use graph::*;
use pixl_engine::graph::nodes::multi::align_translation::AlignTranslation;
use pixl_engine::graph::nodes::multi::focus_stack::FocusStack;
use pixl_engine::graph::nodes::multi::frame_use::{FrameUse, StackedBy};
use pixl_engine::graph::nodes::multi::merge_hdr::{HdrExposure, MergeHdr};
use pixl_engine::graph::nodes::pixel_source::{
    CallerPixels, PixelAlpha, PixelColour, PixelSamples, PixelSource, SignalRange,
};
use pixl_engine::graph::{
    Graph, NodeKind, Output, Placement, RenderRequest, RenderSpan, Resources, Uid, Value, render,
};
use pixl_engine::{AlignReport, FrameUseReport, PixlError, Rational, Threads, Time};

/// A linear picture whose every channel at `(x, y)` is `value(x, y)`.
fn drawn(w: u32, h: u32, channels: u8, value: impl Fn(u32, u32) -> f32) -> Arc<CallerPixels> {
    let samples = (0..w * h)
        .flat_map(|i| vec![value(i % w, i / w); usize::from(channels)])
        .collect();
    Arc::new(CallerPixels {
        width: w,
        height: h,
        channels,
        samples: PixelSamples::F32(samples),
    })
}

/// Smooth aperiodic texture within `0.05..0.95`.
fn texture(x: u32, y: u32) -> f32 {
    let (x, y) = (x as f32, y as f32);
    0.5 + 0.2 * (x / 23.0).sin() + 0.15 * (x / 61.0 + y / 17.0).sin() + 0.1 * (y / 13.0).sin()
}

/// What `kind` makes of `frames`, wired to `ports` in order.
fn made(
    kind: NodeKind,
    ports: &[&str],
    frames: &[Arc<CallerPixels>],
    threads: u32,
) -> Result<Value, PixlError> {
    let mut res = Resources::empty();
    let mut nodes = Vec::new();
    for (i, frame) in frames.iter().enumerate() {
        let source = NodeKind::PixelSource(PixelSource {
            key: i.to_string(),
            colour: PixelColour::WorkingLinear { peak_nits: 203.0 },
            range: SignalRange::Full,
            alpha: PixelAlpha::None,
        });
        nodes.push(node(i as u128 + 1, source, &[]));
        res.pixels.insert(i.to_string(), frame.clone());
    }
    let inputs: Vec<(&str, u128)> = ports
        .iter()
        .zip(1..)
        .map(|(&port, uid)| (port, uid))
        .collect();
    nodes.push(node(100, kind, &inputs));
    let report = render(RenderRequest {
        graph: Arc::new(Graph {
            nodes,
            outputs: vec![Output {
                name: "out".into(),
                from: Uid(100),
            }],
        }),
        outputs: vec!["out".into()],
        at: Time::ZERO,
        span: RenderSpan::Instant,
        roi: None,
        scale: Rational { num: 1, den: 1 },
        placement: Placement::Cpu,
        threads: Threads::Scoped(threads),
        limits: None,
        cancel: None,
        cache: None,
        resources: res,
    })?;
    Ok(report.outputs[0].1.clone())
}

/// The colour samples of a made picture, as bits.
fn bits(value: Result<Value, PixlError>) -> Vec<u32> {
    match value.unwrap() {
        Value::Image(image) => image
            .rgb
            .cpu()
            .unwrap()
            .iter()
            .map(|v| v.to_bits())
            .collect(),
        other => panic!("no image: {other:?}"),
    }
}

fn refused(value: Result<Value, PixlError>, want: &str) -> String {
    match value {
        Err(PixlError::InvalidRequest { field, detail }) => {
            assert!(field.ends_with(want), "{field} for {want}");
            detail
        }
        other => panic!("{want}: {:?}", other.map(|_| "made")),
    }
}

fn aligned(
    max_shift: [u32; 2],
    reference: &Arc<CallerPixels>,
    moving: &Arc<CallerPixels>,
    threads: u32,
) -> Result<AlignReport, PixlError> {
    let kind = NodeKind::AlignTranslation(AlignTranslation { max_shift });
    let frames = [reference.clone(), moving.clone()];
    match made(kind, &["reference", "moving"], &frames, threads)? {
        Value::Measurement(m) => Ok(m.downcast_ref::<AlignReport>().unwrap().clone()),
        other => panic!("no report: {other:?}"),
    }
}

#[test]
fn a_picture_aligns_with_itself_at_zero_with_score_one() {
    let picture = drawn(640, 640, 3, texture);
    for max_shift in [[8, 8], [0, 0]] {
        let report = aligned(max_shift, &picture, &picture, 1).unwrap();
        assert_eq!(report.shift_px, [0, 0]);
        assert!(report.score > 0.999, "score {}", report.score);
        assert!(report.second_peak <= report.score && report.second_peak >= -1.0);
        // The coarse search is at most 256 px a side.
        assert!((report.scale_factor - 256.0 / 640.0).abs() < 1e-12);
        assert_eq!(report, aligned(max_shift, &picture, &picture, 4).unwrap());
    }
    let none = made(
        NodeKind::AlignTranslation(AlignTranslation { max_shift: [8, 8] }),
        &["reference", "moving"],
        &[picture.clone(), picture],
        0,
    );
    refused(none, "threads");
    let wide = drawn(96, 40, 3, texture);
    let square = drawn(64, 64, 3, texture);
    match aligned([8, 8], &square, &wide, 1) {
        Err(PixlError::InvalidRequest { field, .. }) => assert!(field.ends_with("moving")),
        other => panic!("aspects: {other:?}"),
    }
}

/// The moving picture is the reference moved 3 right and 2 up:
/// `moving(p) = reference(p − (3, −2))`. The report's convention is
/// `reference(p) ≈ moving(p − s)`, so `s` is the move undone, `(−3, 2)`. The
/// larger pair is found coarsely first and refined.
#[test]
fn a_moved_picture_is_found_where_it_went() {
    for (w, h) in [(200, 160), (640, 480)] {
        let reference = drawn(w, h, 3, |x, y| texture(x + 100, y + 100));
        let moving = drawn(w, h, 3, |x, y| texture(x + 100 - 3, y + 100 + 2));
        let report = aligned([8, 8], &reference, &moving, 2).unwrap();
        assert_eq!(report.shift_px, [-3, 2], "{w}x{h}");
        assert!(report.score > 0.999, "{w}x{h}: score {}", report.score);
    }
}

fn merge(evs: &[f32], frames: &[Arc<CallerPixels>], threads: u32) -> Result<Value, PixlError> {
    let kind = NodeKind::MergeHdr(MergeHdr {
        frames: evs
            .iter()
            .map(|&exposure_ev| HdrExposure {
                exposure_ev,
                shift_px: [0, 0],
            })
            .collect(),
        headroom_nits: 1000.0,
    });
    let ports = vec!["frames"; frames.len()];
    made(kind, &ports, frames, threads)
}

#[test]
fn a_merge_of_one_picture_twice_is_that_picture_on_any_threads() {
    let picture = drawn(32, 24, 3, texture);
    let pair = [picture.clone(), picture];
    let one = merge(&[0.0, 0.0], &pair, 1);
    let Ok(Value::Image(image)) = &one else {
        panic!("no image");
    };
    assert_eq!((image.rect.width, image.rect.height), (32, 24));
    assert_eq!(image.channels, 3);
    for (i, v) in image.rgb.cpu().unwrap().iter().enumerate() {
        let p = (i / 3) as u32;
        assert!(
            (v - texture(p % 32, p / 32)).abs() < 1e-6,
            "sample {i}: {v}"
        );
    }
    assert_eq!(bits(one), bits(merge(&[0.0, 0.0], &pair, 4)));
}

#[test]
fn a_merge_is_refused_by_the_field_to_change() {
    let colour = drawn(8, 8, 3, texture);
    let grey = drawn(8, 8, 1, texture);
    let one = [colour.clone()];
    let two = [colour.clone(), colour];
    refused(merge(&[0.0], &one, 1), "frames");
    refused(merge(&[0.0, 99.0], &two, 1), "frames[1].exposure_ev");
    refused(merge(&[0.0, 0.0], &[grey.clone(), grey], 1), "frames[0]");
}

fn stacked(frames: &[Arc<CallerPixels>], threads: u32) -> Result<Value, PixlError> {
    let ports = vec!["frames"; frames.len()];
    made(NodeKind::FocusStack(FocusStack {}), &ports, frames, threads)
}

/// Grey frames in eighths: a constant added leaves every focus energy equal
/// exactly, and ties go to the first frame.
#[test]
fn a_focus_stack_copies_the_first_of_equals_bit_for_bit() {
    let eighths = |x: u32, y: u32| ((x * 5 + y * 3) % 7) as f32 / 8.0;
    let first = drawn(24, 16, 1, eighths);
    let raised = drawn(24, 16, 1, |x, y| eighths(x, y) + 0.125);
    let want: Vec<u32> = (0..24 * 16)
        .map(|i| eighths(i % 24, i / 24).to_bits())
        .collect();
    assert_eq!(bits(stacked(&[first.clone(), first.clone()], 4)), want);
    assert_eq!(bits(stacked(&[first, raised], 4)), want);
}

#[test]
fn a_focus_stack_is_the_same_on_any_threads_and_refused_by_field() {
    let flat = drawn(31, 17, 3, |_, _| 0.5);
    let sharp = drawn(31, 17, 3, |x, y| f32::from(u8::from((x + y) % 2 == 0)));
    let pair = [flat.clone(), sharp];
    assert_eq!(bits(stacked(&pair, 1)), bits(stacked(&pair, 4)));

    refused(stacked(std::slice::from_ref(&flat), 1), "frames");
    let other = drawn(16, 16, 3, texture);
    let detail = refused(stacked(&[flat, other], 1), "frames");
    assert!(detail.contains("frame 1"), "{detail}");
}

fn used(of: StackedBy, frames: &[Arc<CallerPixels>], threads: u32) -> FrameUseReport {
    let ports = vec!["frames"; frames.len()];
    match made(NodeKind::FrameUse(FrameUse { of }), &ports, frames, threads).unwrap() {
        Value::Measurement(m) => m.downcast_ref::<FrameUseReport>().unwrap().clone(),
        other => panic!("no report: {other:?}"),
    }
}

/// The first frame is 0.2 on the left and clipped on the right, the second 0.5
/// everywhere. A sample weighs `z(1 − z)`, `z = v^(1/2.2)`: 0.2 outweighs 0.5,
/// a clipped one weighs nothing. So each frame is the largest on one half, and
/// the first has half a picture of its weight against a whole one of the
/// second's.
#[test]
fn a_merge_and_a_stack_say_how_much_of_each_frame_they_used() {
    let w = |v: f64| {
        let z = v.powf(1.0 / 2.2);
        z * (1.0 - z)
    };
    let first = drawn(32, 24, 3, |x, _| if x < 16 { 0.2 } else { 1.0 });
    let second = drawn(32, 24, 3, |_, _| 0.5);
    let merge = StackedBy::MergeHdr(MergeHdr {
        frames: vec![
            HdrExposure {
                exposure_ev: 0.0,
                shift_px: [0, 0],
            };
            2
        ],
        headroom_nits: 1000.0,
    });
    let pair = [first, second];
    let report = used(merge.clone(), &pair, 1);
    let share = 0.5 * w(0.2) / (0.5 * w(0.2) + w(0.5));
    let want = [(share, 0.5), (1.0 - share, 0.5)];
    assert_eq!(report.frames.len(), 2);
    for (got, (weight, largest)) in report.frames.iter().zip(want) {
        assert!((f64::from(got.weight) - weight).abs() < 1e-5, "{got:?}");
        assert_eq!(f64::from(got.largest), largest, "{got:?}");
    }
    assert_eq!(report, used(merge, &pair, 4));

    // A checkerboard is sharper than a flat picture everywhere.
    let flat = drawn(31, 17, 3, |_, _| 0.5);
    let sharp = drawn(31, 17, 3, |x, y| f32::from(u8::from((x + y) % 2 == 0)));
    let report = used(StackedBy::FocusStack(FocusStack {}), &[flat, sharp], 2);
    let shares: Vec<_> = report
        .frames
        .iter()
        .map(|f| (f.weight, f.largest))
        .collect();
    assert_eq!(shares, [(0.0, 0.0), (1.0, 1.0)]);
}
