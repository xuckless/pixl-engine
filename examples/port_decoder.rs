//! Bring your own decoder: the frame-source port (`FrameProvider`).
//!
//! The port asks for the clip's size and length and, for any time asked in
//! any order, the last frame at or before it with its layout and colour
//! stated. PIXL gives that frame to any graph as linear PixlRGB through a
//! `FrameSourceRead` node.
//!
//! The "codec" is Y4M: the example makes a four-frame grey clip itself, then
//! reads it as a host's demuxer would, handing PIXL the stream's own bytes.
//!
//! `cargo run --example port_decoder [directory]`

use std::error::Error;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use pixl_engine::frame::{
    FrameChroma, FrameLayout, FrameSample, FrameSiting, MemoryFrame, PlaneAt, RgbOrder, YuvMatrix,
    YuvPlanes,
};
use pixl_engine::graph::nodes::memory_frame::EncodeFrame;
use pixl_engine::graph::nodes::pipeline::encode_file::{OutputSignal, SdrSignal, SdrSpace};
use pixl_engine::graph::nodes::pixel_source::{PixelAlpha, PixelColour, SignalRange};
use pixl_engine::graph::nodes::time::frame_source_read::FrameSourceRead;
use pixl_engine::graph::{
    Frame, FrameProvider, Graph, Input, Node, NodeKind, Output, Placement, RenderRequest,
    RenderSpan, Resources, Uid, Value, render,
};
use pixl_engine::{
    ColorSpaceRef, Dither, GamutMap, PixlError, Rational, RenderingIntent, Threads, Time,
};

const WIDTH: u32 = 8;
const HEIGHT: u32 = 4;
const FPS: u32 = 25;
/// Each frame's luma, limited range: black, a third, two thirds, white.
const LUMA: [u8; 4] = [16, 89, 162, 235];

/// A Y4M stream in memory, indexed once: where each frame's planes begin.
struct Y4m {
    bytes: Arc<Vec<u8>>,
    starts: Vec<u64>,
}

impl FrameProvider for Y4m {
    fn frame(&self, at: Time) -> Result<Frame, PixlError> {
        // A frame is shown until the next, so the index is rounded down; the
        // clip's very end shows its last.
        let index = i128::from(at.ticks) * i128::from(FPS) / i128::from(at.timescale);
        let start = self.starts[(index as usize).min(self.starts.len() - 1)];
        let (w, h) = (u64::from(WIDTH), u64::from(HEIGHT));
        let (luma, chroma) = (w * h, (w / 2) * (h / 2));
        let plane = |offset, stride| PlaneAt {
            offset: start + offset,
            stride,
        };
        Ok(Frame::Memory {
            frame: MemoryFrame {
                width: WIDTH,
                height: HEIGHT,
                layout: FrameLayout::Yuv {
                    planes: YuvPlanes::Planar {
                        chroma: FrameChroma::Quarter {
                            siting: FrameSiting::Center,
                        },
                    },
                    sample: FrameSample::U8,
                    range: SignalRange::Limited,
                    matrix: YuvMatrix::Bt709,
                    alpha: PixelAlpha::None,
                },
                planes: vec![plane(0, w), plane(luma, w / 2), plane(luma + chroma, w / 2)],
                colour: PixelColour::Space {
                    space: ColorSpaceRef::Rec709,
                },
            },
            // The whole stream, shared: the plane offsets find the frame.
            bytes: self.bytes.clone(),
        })
    }

    fn duration(&self) -> Time {
        Time {
            ticks: self.starts.len() as i64,
            timescale: FPS,
        }
    }

    fn size(&self) -> (u32, u32) {
        (WIDTH, HEIGHT)
    }
}

/// The clip: a Y4M header, then each frame's luma and neutral chroma.
fn clip() -> Y4m {
    let mut bytes =
        format!("YUV4MPEG2 W{WIDTH} H{HEIGHT} F{FPS}:1 Ip A1:1 C420jpeg\n").into_bytes();
    let luma = (WIDTH * HEIGHT) as usize;
    let starts = LUMA
        .map(|y| {
            bytes.extend_from_slice(b"FRAME\n");
            let start = bytes.len() as u64;
            bytes.resize(bytes.len() + luma, y);
            bytes.resize(bytes.len() + luma / 2, 128);
            start
        })
        .to_vec();
    Y4m {
        bytes: Arc::new(bytes),
        starts,
    }
}

/// Renders the clip's frames out of order and writes them one under another
/// as `port_decoder.ppm`.
pub fn run(dir: &Path) -> Result<String, Box<dyn Error>> {
    let read = Node {
        uid: Uid(1),
        name: String::new(),
        kind: NodeKind::FrameSourceRead(FrameSourceRead { key: "clip".into() }),
        curves: Vec::new(),
        inputs: Vec::new(),
    };
    let write = Node {
        uid: Uid(2),
        name: String::new(),
        kind: NodeKind::EncodeFrame(EncodeFrame {
            layout: FrameLayout::Rgb {
                order: RgbOrder::Rgb,
                sample: FrameSample::U8,
                range: SignalRange::Full,
                alpha: PixelAlpha::None,
            },
            signal: OutputSignal::Sdr(SdrSignal {
                space: SdrSpace::Rec709,
                intent: RenderingIntent::RelativeColorimetric,
                black_point_compensation: false,
                gamut: GamutMap::Clip,
            }),
            dither: Dither::None,
        }),
        curves: Vec::new(),
        inputs: vec![Input {
            port: "image".into(),
            from: Uid(1),
        }],
    };
    let graph = Graph {
        nodes: vec![read, write],
        outputs: vec![Output {
            name: "rgb".into(),
            from: Uid(2),
        }],
    };
    let source: Arc<dyn FrameProvider> = Arc::new(clip());
    let asked = [3, 0, 2, 1];
    let mut ppm = format!("P6 {WIDTH} {} 255\n", HEIGHT * asked.len() as u32).into_bytes();
    for frame in asked {
        let report = render(RenderRequest {
            graph: graph.clone(),
            outputs: vec!["rgb".into()],
            at: Time {
                ticks: frame,
                timescale: FPS,
            },
            span: RenderSpan::Instant,
            roi: None,
            scale: Rational { num: 1, den: 1 },
            placement: Placement::Cpu,
            threads: Threads::Scoped(2),
            limits: None,
            cancel: None,
            cache: None,
            resources: Resources {
                stills: Default::default(),
                plugins: Default::default(),
                frame_sources: [("clip".to_string(), source.clone())].into(),
                audio_sources: Default::default(),
                files: Default::default(),
                model_sessions: Vec::new(),
                fonts: Default::default(),
                gpu_frames: Default::default(),
                meshes: Default::default(),
                pixels: Default::default(),
            },
        })?;
        let Value::Encoded(rgb) = &report.outputs[0].1 else {
            return Err("EncodeFrame made no bytes".into());
        };
        ppm.extend_from_slice(rgb);
    }
    let path = dir.join("port_decoder.ppm");
    std::fs::write(&path, ppm)?;
    Ok(format!(
        "frames {asked:?} of a Y4M clip, decoded by the example, in {}",
        path.display()
    ))
}

fn main() -> Result<(), Box<dyn Error>> {
    let dir = std::env::args_os()
        .nth(1)
        .map_or_else(std::env::temp_dir, PathBuf::from);
    println!("{}", run(&dir)?);
    Ok(())
}
