//! Bring your own encoder: render frame by frame and hand each to it.
//!
//! The port asks nothing of the host's encoder: PIXL never calls it. The host
//! states the layout and signal an `EncodeFrame` node writes, renders one time
//! after another and submits what comes out. PIXL gives the frame's planes
//! (one after another, no padding, rounded once) and, for the same interval,
//! the sound as floats, which `PcmFormat` turns into the encoder's samples.
//!
//! The "encoder" writes Y4M and WAV: a grey picture fading up over five
//! frames, with a square wave.
//!
//! `cargo run --example port_encoder [directory]`

use std::error::Error;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use pixl_engine::frame::{
    FrameChroma, FrameLayout, FrameSample, FrameSiting, YuvMatrix, YuvPlanes,
};
use pixl_engine::graph::nodes::audio::audio_source::AudioSource;
use pixl_engine::graph::nodes::memory_frame::EncodeFrame;
use pixl_engine::graph::nodes::pipeline::encode_file::{OutputSignal, SdrSignal, SdrSpace};
use pixl_engine::graph::nodes::pixel_source::{PixelAlpha, SignalRange};
use pixl_engine::graph::nodes::solid::Solid;
use pixl_engine::graph::{
    AudioValue, ColourState, Curve, Graph, Input, Interp, Key, Node, NodeKind, Output, ParamCurve,
    Placement, Rect, Referred, RenderRequest, RenderSpan, Resources, Uid, Value, render,
};
use pixl_engine::pcm::{PcmFormat, PcmOrder, PcmSample};
use pixl_engine::{Dither, GamutMap, Rational, RenderingIntent, Threads, Time};

const WIDTH: u32 = 64;
const HEIGHT: u32 = 36;
const FPS: u32 = 25;
const FRAMES: i64 = 5;
/// Samples a second.
const RATE: u32 = 48_000;

/// A grey solid fading up, its encoder's frame, and the sound.
fn graph() -> Graph {
    // Linear light 0 at the first frame, 1 at the last, on all three channels.
    let fade = |channel: usize| ParamCurve {
        path: format!("/rgb/{channel}"),
        curve: Curve::Keys(
            [(0, 0.0), (FRAMES - 1, 1.0)]
                .map(|(ticks, value)| Key {
                    at: Time {
                        ticks,
                        timescale: FPS,
                    },
                    value,
                    interp: Interp::Linear,
                })
                .to_vec(),
        ),
    };
    let node = |uid, kind, curves, inputs| Node {
        uid: Uid(uid),
        name: String::new(),
        kind,
        curves,
        inputs,
    };
    let solid = NodeKind::Solid(Solid {
        rect: Rect::new(0, 0, WIDTH, HEIGHT),
        rgb: [0.0; 3],
        alpha: 1.0,
        colour: ColourState {
            headroom_nits: None,
            referred: Referred::Display,
            unbounded: false,
        },
    });
    // What the encoder is told too: 4:2:0, chroma on the left, BT.709.
    let frame = NodeKind::EncodeFrame(EncodeFrame {
        layout: FrameLayout::Yuv {
            planes: YuvPlanes::Planar {
                chroma: FrameChroma::Quarter {
                    siting: FrameSiting::Left,
                },
            },
            sample: FrameSample::U8,
            range: SignalRange::Limited,
            matrix: YuvMatrix::Bt709,
            alpha: PixelAlpha::None,
        },
        signal: OutputSignal::Sdr(SdrSignal {
            space: SdrSpace::Rec709,
            intent: RenderingIntent::RelativeColorimetric,
            black_point_compensation: false,
            gamut: GamutMap::Clip,
        }),
        dither: Dither::None,
    });
    let sound = NodeKind::AudioSource(AudioSource {
        key: "tone".into(),
        window: None,
    });
    let image = Input {
        port: "image".into(),
        from: Uid(1),
    };
    Graph {
        nodes: vec![
            node(1, solid, (0..3).map(fade).collect(), Vec::new()),
            node(2, frame, Vec::new(), vec![image]),
            node(3, sound, Vec::new(), Vec::new()),
        ],
        outputs: vec![
            Output {
                name: "frame".into(),
                from: Uid(2),
            },
            Output {
                name: "sound".into(),
                from: Uid(3),
            },
        ],
    }
}

/// A 1 kHz square wave at half scale, as long as the clip.
fn tone() -> AudioValue {
    let length = RATE / FPS * FRAMES as u32;
    AudioValue {
        samples: (0..length)
            .map(|i| if i / 24 % 2 == 0 { 0.5 } else { -0.5 })
            .collect(),
        rate: RATE,
        channels: 1,
        start: Time::ZERO,
    }
}

/// A 16-bit mono WAV of `samples`.
fn wav(samples: &[u8]) -> Vec<u8> {
    let bytes = samples.len() as u32;
    [
        &b"RIFF"[..],
        &(36 + bytes).to_le_bytes(),
        b"WAVEfmt ",
        &16u32.to_le_bytes(),
        &1u16.to_le_bytes(), // PCM
        &1u16.to_le_bytes(), // channels
        &RATE.to_le_bytes(),
        &(2 * RATE).to_le_bytes(), // bytes a second
        &2u16.to_le_bytes(),       // bytes a frame
        &16u16.to_le_bytes(),
        b"data",
        &bytes.to_le_bytes(),
        samples,
    ]
    .concat()
}

/// Writes `port_encoder.y4m` and `port_encoder.wav`.
pub fn run(dir: &Path) -> Result<String, Box<dyn Error>> {
    let graph = graph();
    let tone = Arc::new(tone());
    let pcm = PcmFormat {
        sample: PcmSample::I16,
        order: PcmOrder::Interleaved,
    };
    let mut video =
        format!("YUV4MPEG2 W{WIDTH} H{HEIGHT} F{FPS}:1 Ip A1:1 C420mpeg2\n").into_bytes();
    let mut audio = Vec::new();
    for i in 0..FRAMES {
        let report = render(RenderRequest {
            graph: graph.clone(),
            outputs: vec!["frame".into(), "sound".into()],
            at: Time {
                ticks: i,
                timescale: FPS,
            },
            // The picture at `at`, and the sound until the next frame.
            span: RenderSpan::Interval {
                duration: Time {
                    ticks: 1,
                    timescale: FPS,
                },
            },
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
                frame_sources: Default::default(),
                audio_sources: [("tone".to_string(), tone.clone())].into(),
                files: Default::default(),
                model_sessions: Vec::new(),
                fonts: Default::default(),
                gpu_frames: Default::default(),
                meshes: Default::default(),
                pixels: Default::default(),
            },
        })?;
        let (Value::Encoded(frame), Value::Audio(sound)) =
            (&report.outputs[0].1, &report.outputs[1].1)
        else {
            return Err("the outputs are not a frame and a sound".into());
        };
        // Here a real encoder is handed the frame and the samples.
        video.extend_from_slice(b"FRAME\n");
        video.extend_from_slice(frame);
        audio.extend(pcm.write(sound, Dither::None)?);
    }
    let (y4m, wave) = (dir.join("port_encoder.y4m"), dir.join("port_encoder.wav"));
    std::fs::write(&y4m, video)?;
    std::fs::write(&wave, wav(&audio))?;
    Ok(format!(
        "{FRAMES} frames in {} and their sound in {}",
        y4m.display(),
        wave.display()
    ))
}

fn main() -> Result<(), Box<dyn Error>> {
    let dir = std::env::args_os()
        .nth(1)
        .map_or_else(std::env::temp_dir, PathBuf::from);
    println!("{}", run(&dir)?);
    Ok(())
}
