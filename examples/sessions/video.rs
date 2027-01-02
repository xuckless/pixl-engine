//! The video sessions: the timeline scrubbed and played under a grade, what
//! one track costs, and a track whose source decodes each frame.
//!
//! Every row keeps no cache: a timeline's frames come round again, and a
//! cached frame is not a measurement.

use super::*;

/// The frames in [`LENGTH`]: playback starts over after them.
const SPAN: i64 = LENGTH.ticks * FPS as i64;

/// The time of playback's frame `i`.
fn played(i: usize) -> Time {
    Time {
        ticks: i as i64 % SPAN,
        timescale: FPS,
    }
}

/// One whole-length clip a track, bottom first, as `(source, opacity)`, on a
/// canvas of `size`.
fn lowered<S: FrameProvider + FrameSource + 'static>(
    host: &mut Host,
    size: [u32; 2],
    tracks: Vec<(Arc<S>, f32)>,
) -> Res<Graph> {
    let mut video_tracks = Vec::new();
    for (t, (source, opacity)) in tracks.into_iter().enumerate() {
        host.resources
            .frame_sources
            .insert(frame_source_key(t, 0), source.clone());
        video_tracks.push(VideoTrack {
            name: String::new(),
            disabled: false,
            grade: None,
            clips: vec![Clip {
                name: String::new(),
                source: ClipSource::Frames(source),
                start: Time::ZERO,
                duration: LENGTH,
                trim_start: Time::ZERO,
                speed: Speed::Constant(Rational { num: 1, den: 1 }),
                between: Between::Asked,
                reverse: false,
                freeze_at: None,
                opacity: Param::Constant(opacity),
                offset: Param::Constant([0.0, 0.0]),
                transition_in: None,
                transition_out: None,
            }],
        });
    }
    let timeline = Timeline {
        width: size[0],
        height: size[1],
        fps: FrameRate::FPS_24,
        video_tracks,
        audio_tracks: Vec::new(),
    };
    Ok(out_of(graph_from_timeline(&timeline, Uid(0))?, "image"))
}

/// `graph` played, a frame a step.
fn playing(mut host: Host, graph: Graph) -> Ready {
    let cache = host.cache.clone();
    let graph = host.held(graph);
    Ready {
        step: Box::new(move |i| host.frame(&graph, played(i), None)),
        cache: Some(cache),
        heard: None,
    }
}

// ── A random frame each step ─────────────────────────────────────────────────

/// The frames [`timeline_frames`] has clips for from its first, 0.5 s to 2 s.
const SCRUBBED: f64 = 36.0;

pub fn scrub(b: &mut Bench) -> Res<()> {
    for &mode in b.modes {
        let host = b.host(mode, 0, resources()?);
        b.row(
            "scrub",
            "three tracks 3840x2160 NV12+P010".into(),
            mode,
            REALTIME,
            move || {
                let Ready {
                    mut step,
                    cache,
                    heard,
                } = timeline_frames(host)?;
                Ok(Ready {
                    // A fixed order that never shows one frame twice running.
                    step: Box::new(move |i| step((place(i) * SCRUBBED) as usize)),
                    cache,
                    heard,
                })
            },
        );
    }
    Ok(())
}

// ── Playing while a grade's slider moves ─────────────────────────────────────

/// [`decoded`]'s frames at `size`: a smaller one is the corner of the 4K one,
/// at its strides.
fn cornered(sample: FrameSample, size: [u32; 2]) -> Decoded {
    let mut source = decoded(sample);
    [source.layout.width, source.layout.height] = size;
    source
}

/// Three tracks, the top one half clear, under the exposure slider of
/// [`sliders`].
fn graded_frames(mut host: Host, size: [u32; 2]) -> Res<Ready> {
    let eight = Arc::new(cornered(FrameSample::U8, size));
    let ten = Arc::new(cornered(FrameSample::High { bits: 10 }, size));
    let tracks = vec![(eight, 1.0), (ten.clone(), 1.0), (ten, 0.6)];
    let mut graph = lowered(&mut host, size, tracks)?;
    let [(_, op, path, from, by), _] = sliders();
    let grade = Uid(FIRST.into());
    let mut inputs = Vec::new();
    for output in &mut graph.outputs {
        inputs.push(Input {
            port: "image".into(),
            from: output.from,
        });
        output.from = grade;
    }
    graph.nodes.push(Node {
        uid: grade,
        name: String::new(),
        kind: stated(json!({"GradeOps": {"space": srgb(), "ops": [op]}}))?,
        curves: Vec::new(),
        inputs,
    });
    let cache = host.cache.clone();
    let mut graph = host.held(graph);
    Ok(Ready {
        step: Box::new(move |i| {
            let moved = set(grade, path, json!(from + 40.0 * by * place(i)));
            edit_graph(Arc::make_mut(&mut graph), &[moved])?;
            host.frame(&graph, played(i), None)
        }),
        cache: Some(cache),
        heard: None,
    })
}

pub fn play_graded(b: &mut Bench) -> Res<()> {
    for size in [UHD, HD] {
        for &mode in b.modes {
            let host = b.host(mode, 0, resources()?);
            b.row(
                "play_graded",
                format!("three tracks {}x{} NV12+P010", size[0], size[1]),
                mode,
                playback(size),
                move || graded_frames(host, size),
            );
        }
    }
    Ok(())
}

// ── One track ────────────────────────────────────────────────────────────────

/// `(name, size, sample)`.
const ONE: [(&str, [u32; 2], FrameSample); 3] = [
    ("3840x2160 NV12", UHD, FrameSample::U8),
    ("3840x2160 P010", UHD, FrameSample::High { bits: 10 }),
    ("1920x1080 NV12", HD, FrameSample::U8),
];

pub fn play_one(b: &mut Bench) -> Res<()> {
    for (name, size, sample) in ONE {
        for &mode in b.modes {
            let mut host = b.host(mode, 0, resources()?);
            b.row("play_one", name.into(), mode, playback(size), move || {
                let source = Arc::new(cornered(sample, size));
                let graph = lowered(&mut host, size, vec![(source, 1.0)])?;
                Ok(playing(host, graph))
            });
        }
    }
    Ok(())
}

/// [`playing`] as a player that reads ahead does: two threads, each on every
/// other frame, so the next one is under way while this one comes back. A step
/// is a frame handed over.
fn ahead(hosts: [Host; 2], graph: Graph) -> Ready {
    let workers = hosts.map(|mut host| {
        let graph = host.held(graph.clone());
        let (ask, asked) = std::sync::mpsc::channel();
        let (give, given) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            for i in asked {
                if give.send(host.frame(&graph, played(i), None)).is_err() {
                    return;
                }
            }
        });
        (ask, given)
    });
    let gone = || PixlError::invalid("frame", "the thread that makes it is gone");
    let mut begun = 0;
    Ready {
        step: Box::new(move |i| {
            while begun < i + 2 {
                workers[begun % 2].0.send(begun).map_err(|_| gone())?;
                begun += 1;
            }
            workers[i % 2].1.recv().map_err(|_| gone())?
        }),
        cache: None,
        heard: None,
    }
}

pub fn play_ahead(b: &mut Bench) -> Res<()> {
    for (name, size, sample) in ONE {
        for &mode in b.modes {
            let mut hosts = [0; 2].map(|_| b.host(mode, 0, Resources::empty()));
            for host in &mut hosts {
                host.resources = resources()?;
            }
            b.row("play_ahead", name.into(), mode, playback(size), move || {
                let source = Arc::new(cornered(sample, size));
                let graph = lowered(&mut hosts[0], size, vec![(source, 1.0)])?;
                hosts[1].resources = hosts[0].resources.clone();
                Ok(ahead(hosts, graph))
            });
        }
    }
    Ok(())
}

// ── One track that decodes ───────────────────────────────────────────────────

/// Stored JPEGs, one decoded to 4:2:0 for every frame asked: the host's
/// decoder is in the time. Not an inter-frame codec such as H.264.
struct Jpegs {
    layout: MemoryFrame,
    files: Vec<Vec<u8>>,
}

fn jpeg_error(e: turbojpeg::Error) -> PixlError {
    PixlError::invalid("jpeg", e)
}

/// Four frames of `size`, each a moving ramp under a fine hashed texture. The
/// sides are multiples of 16, or 1080, so the decoded planes are packed.
fn jpegs([width, height]: [u32; 2]) -> Res<Jpegs> {
    let layout = FrameLayout::Yuv {
        planes: YuvPlanes::Planar {
            chroma: FrameChroma::Yuv420 {
                siting: FrameSiting::Centre,
            },
        },
        sample: FrameSample::U8,
        range: SignalRange::Full,
        matrix: YuvMatrix::Bt601,
        alpha: PixelAlpha::None,
    };
    let (w, h) = (width as usize, height as usize);
    let files = (0..4)
        .map(|n| {
            let rgb: Vec<u8> = (0..w * h)
                .flat_map(|i| {
                    let (x, y) = (i % w, i / w);
                    let hash = (i as u32).wrapping_mul(2_654_435_761) >> 29;
                    [x / 16 + n * 9, y / 16, (x + y) / 32].map(|v| (v % 248) as u8 + hash as u8)
                })
                .collect();
            let image = turbojpeg::Image {
                pixels: rgb.as_slice(),
                width: w,
                pitch: 3 * w,
                height: h,
                format: turbojpeg::PixelFormat::RGB,
            };
            turbojpeg::compress(image, 90, turbojpeg::Subsamp::Sub2x2)
                .map(|file| file.to_vec())
                .map_err(jpeg_error)
        })
        .collect::<Res<Vec<_>>>()?;
    Ok(Jpegs {
        layout: MemoryFrame {
            width,
            height,
            layout,
            planes: layout.packed(width, height).0,
            fields: FrameFields::Progressive,
            colour: PixelColour::Space {
                space: ColourSpaceRef::Srgb,
            },
        },
        files,
    })
}

impl FrameProvider for Jpegs {
    fn frame(&self, at: Time) -> Res<Frame> {
        let n = at.frame_index(FrameRate::FPS_24) as usize;
        let image =
            turbojpeg::decompress_to_yuv(&self.files[n % self.files.len()]).map_err(jpeg_error)?;
        Ok(Frame::Memory {
            frame: self.layout.clone(),
            bytes: Arc::new(image.pixels),
        })
    }
    fn duration(&self) -> Time {
        LENGTH
    }
    fn size(&self) -> (u32, u32) {
        (self.layout.width, self.layout.height)
    }
    fn describes(&self) -> Option<MemoryFrame> {
        Some(self.layout.clone())
    }
}

impl FrameSource for Jpegs {
    fn frame(&self, _at: Time) -> Res<Image> {
        Err(PixlError::invalid(
            "frame",
            "read through Resources::frame_sources",
        ))
    }
    fn duration(&self) -> Time {
        LENGTH
    }
}

pub fn decode_play(b: &mut Bench) -> Res<()> {
    for size in [UHD, HD] {
        for &mode in b.modes {
            let mut host = b.host(mode, 0, resources()?);
            let name = format!("{}x{} a JPEG decoded a frame", size[0], size[1]);
            b.row("decode_play", name, mode, playback(size), move || {
                let graph = lowered(&mut host, size, vec![(Arc::new(jpegs(size)?), 1.0)])?;
                Ok(playing(host, graph))
            });
        }
    }
    Ok(())
}
