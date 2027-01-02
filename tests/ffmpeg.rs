//! PIXL's memory frames against FFmpeg's, both ways, in the pixel formats
//! people's decoders and encoders use. zimg (FFmpeg's `zscale`) is the other
//! implementation: the same frame must be the same picture to both.
//!
//! Needs an `ffmpeg` with zscale, so it is run by hand:
//! `cargo test --test ffmpeg -- --ignored`.

use std::collections::HashMap;
use std::io::Write;
use std::process::{Command, Stdio};
use std::sync::Arc;

use pixl_engine::frame::*;
use pixl_engine::graph::nodes::memory_frame::{EncodeFrame, MemoryFrameRead};
use pixl_engine::graph::nodes::pipeline::encode_file::{
    HdrTransfer, OutputSignal, SdrSignal, SdrSpace,
};
use pixl_engine::graph::nodes::pixel_source::{PixelAlpha, PixelColour, SignalRange};
use pixl_engine::graph::{
    Graph, Input, Node, NodeKind, Output, Placement, RenderRequest, RenderSpan, Resources, Uid,
    Value, render,
};
use pixl_engine::*;

const W: u32 = 64;
const H: u32 = 48;

/// `input` through FFmpeg's filter `vf`, as raw frames of `pix_fmt`.
fn ffmpeg(input: &[&str], stdin: Option<&[u8]>, vf: &str, pix_fmt: &str) -> Vec<u8> {
    let mut run = Command::new("ffmpeg")
        .args(["-v", "error"])
        .args(input)
        .args(["-frames:v", "1", "-vf", vf, "-pix_fmt", pix_fmt])
        .args(["-f", "rawvideo", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .expect("ffmpeg runs");
    let mut pipe = run.stdin.take().unwrap();
    pipe.write_all(stdin.unwrap_or(&[])).unwrap();
    drop(pipe);
    let out = run.wait_with_output().unwrap();
    assert!(out.status.success(), "ffmpeg {input:?} {vf}");
    out.stdout
}

fn raw(pix_fmt: &str) -> [String; 6] {
    ["-f", "rawvideo", "-pix_fmt", pix_fmt, "-s", "64x48"].map(String::from)
}

fn graph(kinds: Vec<NodeKind>) -> Graph {
    let nodes = kinds.into_iter().zip(1u128..).map(|(kind, n)| Node {
        uid: Uid(n),
        name: String::new(),
        inputs: (n > 1)
            .then(|| Input {
                port: "image".into(),
                from: Uid(n - 1),
            })
            .into_iter()
            .collect(),
        kind: kind.into(),
        curves: Vec::new(),
    });
    let nodes: Vec<Node> = nodes.collect();
    Graph {
        outputs: vec![Output {
            name: "frame".into(),
            from: Uid(nodes.len() as u128),
        }],
        nodes,
    }
}

/// `bytes`, a frame of `from`, as a frame of `to`, in one colour space.
fn through(from: FrameLayout, bytes: Vec<u8>, to: FrameLayout, space: &Space) -> Vec<u8> {
    let read = MemoryFrameRead {
        key: "in".into(),
        frame: MemoryFrame {
            width: W,
            height: H,
            layout: from,
            planes: from.packed(W, H).0,
            fields: FrameFields::Progressive,
            colour: PixelColour::Space {
                space: space.colour.clone(),
            },
        },
    };
    let write = EncodeFrame {
        layout: to,
        signal: space.signal.clone(),
        dither: Dither::None,
    };
    let report = render(RenderRequest {
        graph: graph(vec![
            NodeKind::MemoryFrameRead(read),
            NodeKind::EncodeFrame(write),
        ])
        .into(),
        outputs: vec!["frame".into()],
        at: Time::new(0, 1).unwrap(),
        span: RenderSpan::Instant,
        roi: None,
        scale: Rational { num: 1, den: 1 },
        placement: Placement::Cpu,
        resources: Resources {
            stills: HashMap::new(),
            plugins: HashMap::new(),
            frame_sources: HashMap::new(),
            audio_sources: HashMap::new(),
            files: HashMap::from([("in".to_string(), Arc::new(bytes))]),
            model_sessions: Vec::new(),
            fonts: HashMap::new(),
            gpu_frames: HashMap::new(),
            meshes: HashMap::new(),
            pixels: HashMap::new(),
        },
        threads: Threads::Scoped(4),
        limits: None,
        cancel: None,
        cache: None,
    })
    .unwrap();
    match &report.outputs[0].1 {
        Value::Encoded(bytes) => bytes.to_vec(),
        other => panic!("{:?}", other.ty()),
    }
}

struct Space {
    colour: ColourSpaceRef,
    signal: OutputSignal,
    matrix: YuvMatrix,
    /// zscale's primaries, transfer and matrix.
    names: [&'static str; 3],
}

fn spaces() -> [Space; 2] {
    [
        Space {
            colour: ColourSpaceRef::Rec709,
            signal: OutputSignal::Sdr(SdrSignal {
                space: SdrSpace::Rec709,
                intent: RenderingIntent::RelativeColorimetric,
                black_point_compensation: false,
                gamut: GamutMap::Clip,
            }),
            matrix: YuvMatrix::Bt709,
            names: ["709", "709", "709"],
        },
        Space {
            colour: ColourSpaceRef::Rec2100Pq,
            signal: OutputSignal::Hdr {
                transfer: HdrTransfer::Pq,
                peak_nits: 10_000.0,
                limit: HdrLimit::Clip,
            },
            matrix: YuvMatrix::Bt2020,
            names: ["2020", "smpte2084", "2020_ncl"],
        },
    ]
}

/// FFmpeg's name for each format, with PIXL's.
fn formats() -> Vec<(&'static str, YuvPlanes, FrameSample)> {
    let quarter = FrameChroma::Yuv420 {
        siting: FrameSiting::Left,
    };
    let siting = RowSiting::Left;
    let half = FrameChroma::Yuv422 { siting };
    let full = FrameChroma::Yuv444;
    let (ten, high) = (
        FrameSample::Low { bits: 10 },
        FrameSample::High { bits: 10 },
    );
    let twelve = FrameSample::Low { bits: 12 };
    vec![
        (
            "yuv420p",
            YuvPlanes::Planar { chroma: quarter },
            FrameSample::U8,
        ),
        ("nv12", YuvPlanes::CbCr { chroma: quarter }, FrameSample::U8),
        ("nv21", YuvPlanes::CrCb { chroma: quarter }, FrameSample::U8),
        ("yuv420p10le", YuvPlanes::Planar { chroma: quarter }, ten),
        ("p010le", YuvPlanes::CbCr { chroma: quarter }, high),
        ("yuv420p12le", YuvPlanes::Planar { chroma: quarter }, twelve),
        (
            "yuv422p",
            YuvPlanes::Planar { chroma: half },
            FrameSample::U8,
        ),
        ("yuv422p10le", YuvPlanes::Planar { chroma: half }, ten),
        ("p210le", YuvPlanes::CbCr { chroma: half }, high),
        ("nv16", YuvPlanes::CbCr { chroma: half }, FrameSample::U8),
        ("yuyv422", YuvPlanes::Yuyv { siting }, FrameSample::U8),
        ("uyvy422", YuvPlanes::Uyvy { siting }, FrameSample::U8),
        ("y210le", YuvPlanes::Yuyv { siting }, high),
        (
            "yuv444p",
            YuvPlanes::Planar { chroma: full },
            FrameSample::U8,
        ),
        ("yuv444p10le", YuvPlanes::Planar { chroma: full }, ten),
        (
            "yuv444p16le",
            YuvPlanes::Planar { chroma: full },
            FrameSample::Low { bits: 16 },
        ),
    ]
}

const RGB48: FrameLayout = FrameLayout::Rgb {
    order: RgbOrder::Rgb,
    sample: FrameSample::Low { bits: 16 },
    range: SignalRange::Full,
    alpha: PixelAlpha::None,
};

/// The most two frames of 16-bit words or bytes differ, in their full scale,
/// away from the edges, where the two repeat different samples.
fn apart(a: &[u8], b: &[u8]) -> f32 {
    let word = |v: &[u8], i: usize| f32::from(u16::from_le_bytes([v[2 * i], v[2 * i + 1]]));
    assert_eq!(a.len(), b.len());
    let inside = |i: usize| {
        let (x, y) = (i / 3 % W as usize, i / 3 / W as usize);
        (4..W as usize - 4).contains(&x) && (4..H as usize - 4).contains(&y)
    };
    (0..a.len() / 2)
        .filter(|&i| inside(i))
        .map(|i| (word(a, i) - word(b, i)).abs() / 65_535.0)
        .fold(0.0, f32::max)
}

#[test]
#[ignore = "needs an ffmpeg with zscale; run by hand"]
fn ffmpegs_frames_are_the_same_picture_both_ways() {
    // Smooth, so halving chroma loses nothing the two filters disagree on.
    let source =
        "gradients=s=64x48:c0=0x304878:c1=0xC8A070:x0=0:y0=0:x1=63:y1=47:n=2:speed=0.00001";
    let rgb = ffmpeg(&["-f", "lavfi", "-i", source], None, "null", "rgb48le");
    for space in spaces() {
        let [primaries, transfer, matrix] = space.names;
        for range in [SignalRange::Limited, SignalRange::Full] {
            let named = match range {
                SignalRange::Limited => "limited",
                SignalRange::Full => "full",
            };
            for (name, planes, sample) in formats() {
                // zimg works in planar formats; FFmpeg repacks without loss.
                let planar = match name {
                    "nv12" | "nv21" => "yuv420p",
                    "p010le" => "yuv420p10le",
                    "nv16" | "yuyv422" | "uyvy422" => "yuv422p",
                    "p210le" | "y210le" => "yuv422p10le",
                    planar => planar,
                };
                let layout = FrameLayout::Yuv {
                    planes,
                    sample,
                    range,
                    matrix: space.matrix,
                    alpha: PixelAlpha::None,
                };
                let same = format!(
                    "primariesin={primaries}:primaries={primaries}:transferin={transfer}:transfer={transfer}:filter=bilinear:dither=none"
                );
                let repack = format!("scale=in_range={named}:out_range={named},format={name}");
                let to = format!(
                    "zscale={same}:matrixin=gbr:matrix={matrix}:rangein=full:range={named}:chromal=left,format={planar},{repack}"
                );
                let from = format!(
                    "format={planar},zscale={same}:matrixin={matrix}:matrix=gbr:rangein={named}:range=full:chromalin=left,format=gbrp16le"
                );
                let args = |fmt: &str| {
                    let mut all: Vec<String> = raw(fmt).to_vec();
                    all.extend(["-i".to_string(), "-".to_string()]);
                    all
                };
                let run = |fmt: &str, bytes: &[u8], vf: &str, out: &str| {
                    let args = args(fmt);
                    let args: Vec<&str> = args.iter().map(String::as_str).collect();
                    ffmpeg(&args, Some(bytes), vf, out)
                };
                let theirs = run("rgb48le", &rgb, &to, name);
                let ours = through(RGB48, rgb.clone(), layout, &space);
                assert_eq!(ours.len(), theirs.len(), "{name}");
                // Each frame as FFmpeg reads it, then theirs as PIXL does.
                let by_ffmpeg = |frame: &[u8]| run(name, frame, &from, "rgb48le");
                let read = by_ffmpeg(&theirs);
                let out = apart(&by_ffmpeg(&ours), &read);
                let back = apart(&through(layout, theirs, RGB48, &space), &read);
                let step = match sample {
                    FrameSample::U8 => 1.0 / 255.0,
                    FrameSample::Low { bits } | FrameSample::High { bits } => {
                        1.0 / ((1u32 << bits) - 1) as f32
                    }
                    FrameSample::F16 | FrameSample::F32 => 0.0,
                };
                println!(
                    "{name:12} {named:8} {matrix:9} out {:.2} steps, in {back:.6}",
                    out / step
                );
                // Out: each rounds once, so a code apart in Y, Cb and Cr.
                assert!(out < 4.0 * step + 1e-4, "{name} {named} {matrix}: {out}");
                assert!(back < 2e-4, "{name} {named} {matrix}: {back}");
            }
        }
    }
}
