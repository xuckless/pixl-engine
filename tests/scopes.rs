//! E76: `Measure`'s scopes — the waveform (luma and per channel), the
//! vectorscope and the u′v′ density, on stated grids.
//!
//! Synthetic frames enter as `PixelSource`s in the working space, whose
//! grids are known in closed form (a horizontal ramp is a diagonal
//! waveform; a primary lands on the cell its Cb/Cr names; grey on D65's
//! u′v′), every refusal by field, and the photograph in `tests/images/`
//! measured at one and seven threads.
//!
//! The working-space measurement has no encoded domain: luma is PixlRGB's
//! own Y (the published `Y` row), not Rec.709's on encoded values.

use pixl_engine::graph::Placement;
use pixl_engine::graph::nodes::pipeline::decode_file::DecodeFile;
use pixl_engine::graph::nodes::pipeline::lens_correction::LensCorrection as LensNode;
use pixl_engine::graph::nodes::pipeline::measure::Measure as MeasureNode;
use pixl_engine::graph::nodes::pipeline::{DecodeScale, FileSource, SourceColour};
use pixl_engine::graph::nodes::pixel_source::{
    CallerPixels, PixelAlpha, PixelColour, PixelSamples, PixelSource, SignalRange,
};
use pixl_engine::graph::*;
use pixl_engine::*;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;

const PNG_SDR: &str = "sfsfs.png"; // 3084x1344 RGBA 8-bit

/// The working space's luma: PixlRGB's published `Y` row (`docs/pixlrgb`).
const PIXLRGB_LUMA: [f64; 3] = [0.337_743_78, 0.675_387_67, -0.013_131_45];

fn fixture(name: &str) -> String {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/images")
        .join(name);
    assert!(path.exists(), "missing fixture {}", path.display());
    path.to_string_lossy().into_owned()
}

fn empty_resources() -> Resources {
    Resources {
        stills: HashMap::new(),
        plugins: HashMap::new(),
        frame_sources: HashMap::new(),
        audio_sources: HashMap::new(),
        files: HashMap::new(),
        model_sessions: Vec::new(),
        fonts: HashMap::new(),
        gpu_frames: HashMap::new(),
        meshes: HashMap::new(),
        pixels: HashMap::new(),
    }
}

fn measure(at: MeasureAt, domain: AnalysisDomain, scopes: Option<ScopeSpec>) -> Measure {
    Measure {
        at,
        domain,
        bins: 256,
        percentiles: vec![],
        clip_low: 0.0,
        clip_high: 1.0,
        hue_bins: 12,
        stride: 1,
        transparent: TransparentPixels::Exclude,
        noise: false,
        scopes,
    }
}

/// A `Measure` node over `from`, rendered at `threads`.
fn run_measure(
    nodes: Vec<Node>,
    last: Uid,
    measure: Measure,
    threads: u32,
    limits: Option<Limits>,
    cancel: Option<Arc<CancelToken>>,
    resources: Resources,
) -> Result<(RenderReport, ImageStats), PixlError> {
    let mut next = nodes.iter().map(|n| n.uid.0).max().unwrap_or(0) + 1;
    let mut uid = || {
        let u = Uid(next);
        next += 1;
        u
    };
    let mut nodes = nodes;
    let node = uid();
    nodes.push(Node {
        uid: node,
        name: "measure".into(),
        kind: NodeKind::Measure(MeasureNode {
            measure,
            signal: None,
        }),
        curves: Vec::new(),
        inputs: vec![Input {
            port: "image".into(),
            from: last,
        }],
    });
    let report = render(RenderRequest {
        graph: Graph {
            nodes,
            outputs: vec![Output {
                name: "measure".into(),
                from: node,
            }],
        },
        outputs: vec!["measure".into()],
        at: Time::ZERO,
        span: RenderSpan::Instant,
        roi: None,
        scale: Rational { num: 1, den: 1 },
        placement: Placement::Cpu,
        threads: pixl_engine::Threads::Scoped(threads),
        limits,
        cancel,
        cache: None,
        resources,
    })?;
    let stats = match &report.outputs[0].1 {
        Value::Measurement(m) => {
            m.downcast_ref::<ImageStats>()
                .cloned()
                .ok_or_else(|| PixlError::Invariant {
                    stage: "test".into(),
                    detail: "the measurement is not ImageStats".into(),
                })?
        }
        other => {
            return Err(PixlError::Invariant {
                stage: "test".into(),
                detail: format!("expected a measurement, got {other:?}"),
            });
        }
    };
    Ok((report, stats))
}

/// Strip the graph executor's `nodes[<uid>].` prefix from a field refusal.
fn bare_error(e: PixlError) -> PixlError {
    match e {
        PixlError::InvalidRequest { field, detail } => {
            let field = field
                .strip_prefix("nodes[")
                .and_then(|rest| rest.find("].").map(|i| rest[i + 2..].to_string()))
                .unwrap_or(field);
            PixlError::InvalidRequest { field, detail }
        }
        other => other,
    }
}

/// A synthetic frame in the working space (`WorkingLinear`): the samples
/// are taken as they stand.
fn pixels(width: u32, height: u32, channels: u8, data: Vec<u8>) -> (Node, Resources) {
    assert_eq!(data.len(), (width * height * channels as u32) as usize);
    let node = Node {
        uid: Uid(1),
        name: "pixels".into(),
        kind: NodeKind::PixelSource(PixelSource {
            key: "px".into(),
            colour: PixelColour::WorkingLinear { peak_nits: 203.0 },
            range: SignalRange::Full,
            alpha: match channels {
                2 | 4 => PixelAlpha::Straight,
                _ => PixelAlpha::None,
            },
        }),
        curves: Vec::new(),
        inputs: Vec::new(),
    };
    let mut resources = empty_resources();
    resources.pixels.insert(
        "px".into(),
        Arc::new(CallerPixels {
            width,
            height,
            channels,
            samples: PixelSamples::U8(data),
        }),
    );
    (node, resources)
}

fn scopes_of_pixels(
    width: u32,
    height: u32,
    channels: u8,
    data: Vec<u8>,
    spec: ScopeSpec,
    threads: u32,
    stride: u32,
) -> Result<ScopeReport, PixlError> {
    let (node, resources) = pixels(width, height, channels, data);
    let (_, stats) = run_measure(
        vec![node],
        Uid(1),
        Measure {
            stride,
            ..measure(MeasureAt::Working, AnalysisDomain::Linear, Some(spec))
        },
        threads,
        None,
        None,
        resources,
    )
    .map_err(bare_error)?;
    Ok(stats.scopes.expect("scopes asked for"))
}

fn scopes_of_file(
    path: &str,
    spec: ScopeSpec,
    threads: u32,
    stride: u32,
) -> Result<ScopeReport, PixlError> {
    let node = Node {
        uid: Uid(1),
        name: "decode".into(),
        kind: NodeKind::DecodeFile(DecodeFile {
            source: FileSource::Path(path.to_string()),
            input: InputFormat::Png,
            colour: SourceColour::Stated {
                space: ColorSpaceRef::Srgb,
            },
            gain_map: None,
            scale: DecodeScale::Full,
        }),
        curves: Vec::new(),
        inputs: Vec::new(),
    };
    let (_, stats) = run_measure(
        vec![node],
        Uid(1),
        Measure {
            stride,
            ..measure(MeasureAt::Working, AnalysisDomain::Linear, Some(spec))
        },
        threads,
        None,
        None,
        empty_resources(),
    )
    .map_err(bare_error)?;
    Ok(stats.scopes.expect("scopes asked for"))
}

/// A synthetic frame written as an untagged PNG (read as sRGB here).
fn png(width: u32, height: u32, channels: u8, data: Vec<u8>) -> Vec<u8> {
    assert_eq!(data.len(), (width * height * channels as u32) as usize);
    let color_type = match channels {
        1 => png::ColorType::Grayscale,
        2 => png::ColorType::GrayscaleAlpha,
        3 => png::ColorType::Rgb,
        4 => png::ColorType::Rgba,
        n => panic!("channels {n}"),
    };
    let mut info = png::Info::default();
    info.width = width;
    info.height = height;
    info.color_type = color_type;
    info.bit_depth = png::BitDepth::Eight;
    let mut out = Vec::new();
    let enc = png::Encoder::with_info(&mut out, info).unwrap();
    let mut w = enc.write_header().unwrap();
    w.write_image_data(&data).unwrap();
    w.finish().unwrap();
    out
}

fn waveform(columns: u32, levels: u32, planes: WaveformPlanes) -> ScopeSpec {
    ScopeSpec {
        waveform: Some(WaveformSpec {
            columns,
            levels,
            planes,
        }),
        vectorscope: None,
        chromaticity: None,
    }
}

fn field_of(r: Result<impl std::fmt::Debug, PixlError>) -> String {
    match r {
        Err(PixlError::InvalidRequest { field, .. }) => field,
        other => panic!("expected InvalidRequest, got {other:?}"),
    }
}

/// The occupied cells of a grid `width` wide, as (row, column, count).
fn occupied(counts: &[u64], width: usize) -> Vec<(usize, usize, u64)> {
    counts
        .iter()
        .enumerate()
        .filter(|&(_, &c)| c > 0)
        .map(|(i, &c)| (i / width, i % width, c))
        .collect()
}

#[test]
fn a_horizontal_ramp_is_a_diagonal_waveform() {
    // Grey, 256 × 4, sample = x: column x holds 4 pixels at level x.
    let (w, h) = (256u32, 4u32);
    let data: Vec<u8> = (0..h).flat_map(|_| 0..=255u8).collect();
    let wf = scopes_of_pixels(
        w,
        h,
        1,
        data.clone(),
        waveform(256, 256, WaveformPlanes::LumaAndChannels),
        4,
        1,
    )
    .unwrap()
    .waveform
    .unwrap();
    assert_eq!((wf.columns, wf.levels), (256, 256));
    let luma = wf.luma.expect("luma asked for");
    assert_eq!(luma.len(), 256 * 256);
    let want: Vec<(usize, usize, u64)> = (0..256).map(|x| (x, x, 4)).collect();
    assert_eq!(occupied(&luma, 256), want);
    assert_eq!(wf.channels.len(), 1, "one grid for a grey frame");
    assert_eq!(wf.channels[0], luma, "a grey sample is its own luma");

    // Fewer columns: strip ⌊x·64/256⌋ = x / 4 holds levels x of its four.
    let wf = scopes_of_pixels(w, h, 1, data, waveform(64, 256, WaveformPlanes::Luma), 4, 1)
        .unwrap()
        .waveform
        .unwrap();
    assert!(wf.channels.is_empty());
    let want: Vec<(usize, usize, u64)> = (0..256).map(|x| (x, x / 4, 4)).collect();
    let mut got = occupied(wf.luma.as_ref().unwrap(), 64);
    got.sort();
    assert_eq!(got, want);
}

#[test]
fn a_parade_holds_each_channel_and_the_luma_its_working_space_mix() {
    // One column of each primary at full scale, 3 × 2.
    let px = [[255u8, 0, 0], [0, 255, 0], [0, 0, 255]];
    let data: Vec<u8> = (0..2).flat_map(|_| px.iter().flatten().copied()).collect();
    let wf = scopes_of_pixels(
        3,
        2,
        3,
        data,
        waveform(3, 100, WaveformPlanes::LumaAndChannels),
        4,
        1,
    )
    .unwrap()
    .waveform
    .unwrap();
    assert_eq!(wf.channels.len(), 3);
    for (c, grid) in wf.channels.iter().enumerate() {
        // Channel c is 1 (top level, 99) in column c, 0 elsewhere.
        let mut want: Vec<(usize, usize, u64)> = (0..3)
            .map(|col| (if col == c { 99 } else { 0 }, col, 2))
            .collect();
        want.sort();
        let mut got = occupied(grid, 3);
        got.sort();
        assert_eq!(got, want, "channel {c}");
    }
    // Luma levels in the working space: ⌊Y_c · 100⌋; blue's negative
    // weight lands at level 0.
    let mut want: Vec<(usize, usize, u64)> = [0usize, 1, 2]
        .into_iter()
        .map(|c| {
            let level = ((PIXLRGB_LUMA[c] * 100.0) as usize).min(99);
            (level, c, 2)
        })
        .collect();
    want.sort();
    let mut got = occupied(wf.luma.as_ref().unwrap(), 3);
    got.sort();
    assert_eq!(got, want);
}

/// The vectorscope cell of an encoded triple, by the documented formula.
fn vectorscope_cell(rgb: [f64; 3], kr: f64, kb: f64, extent: f64, size: usize) -> (usize, usize) {
    let y = kr * rgb[0] + (1.0 - kr - kb) * rgb[1] + kb * rgb[2];
    let cb = (rgb[2] - y) / (2.0 * (1.0 - kb));
    let cr = (rgb[0] - y) / (2.0 * (1.0 - kr));
    let bin = |c: f64| (((c + extent) / (2.0 * extent) * size as f64) as usize).min(size - 1);
    (bin(cr), bin(cb))
}

#[test]
fn primaries_and_grey_land_on_their_vectorscope_cells() {
    let px: [[u8; 3]; 4] = [[255, 0, 0], [0, 255, 0], [0, 0, 255], [128, 128, 128]];
    let data: Vec<u8> = px.iter().flatten().copied().collect();
    for (matrix, kr, kb) in [
        (YCbCrMatrix::Bt709, 0.2126, 0.0722),
        (YCbCrMatrix::Bt601, 0.299, 0.114),
        (YCbCrMatrix::Bt2020Ncl, 0.2627, 0.0593),
    ] {
        let size = 64usize;
        let vs = scopes_of_pixels(
            4,
            1,
            3,
            data.clone(),
            ScopeSpec {
                waveform: None,
                vectorscope: Some(VectorscopeSpec {
                    size: size as u32,
                    matrix,
                    extent: 0.5,
                }),
                chromaticity: None,
            },
            4,
            1,
        )
        .unwrap()
        .vectorscope
        .unwrap();
        assert_eq!(vs.size, 64);
        assert_eq!(vs.outside, 0, "{matrix:?}: 0.5 holds every colour");
        let mut want: Vec<(usize, usize, u64)> = px
            .iter()
            .map(|p| {
                let (r, c) = vectorscope_cell(p.map(|v| v as f64 / 255.0), kr, kb, 0.5, size);
                (r, c, 1)
            })
            .collect();
        want.sort();
        assert_eq!(occupied(&vs.counts, size), want, "{matrix:?}");
        // Red's Cr is 0.5 exactly: the top row, closed at its top.
        assert_eq!(want.iter().filter(|c| c.0 == size - 1).count(), 1);
        // Grey is the centre (Cb and Cr within a rounding of 0).
        let centre = size / 2 - 1..=size / 2;
        assert!(
            want.iter()
                .any(|c| centre.contains(&c.0) && centre.contains(&c.1))
        );
    }

    // A narrower extent leaves the primaries outside, not on the border.
    let vs = scopes_of_pixels(
        4,
        1,
        3,
        data,
        ScopeSpec {
            waveform: None,
            vectorscope: Some(VectorscopeSpec {
                size: 16,
                matrix: YCbCrMatrix::Bt709,
                extent: 0.05,
            }),
            chromaticity: None,
        },
        4,
        1,
    )
    .unwrap()
    .vectorscope
    .unwrap();
    assert_eq!(vs.outside, 3);
    let inside = occupied(&vs.counts, 16);
    assert_eq!(inside.len(), 1);
    assert!((7..=8).contains(&inside[0].0) && (7..=8).contains(&inside[0].1));
}

#[test]
fn grey_lands_on_d65_and_black_has_no_chromaticity() {
    // 10 grey pixels at several levels and 2 black ones.
    let data: Vec<u8> = [20u8, 50, 90, 128, 160, 200, 230, 250, 255, 77, 0, 0]
        .iter()
        .flat_map(|&v| [v, v, v])
        .collect();
    let size = 650usize;
    let ch = scopes_of_pixels(
        12,
        1,
        3,
        data,
        ScopeSpec {
            waveform: None,
            vectorscope: None,
            chromaticity: Some(ChromaticitySpec { size: size as u32 }),
        },
        4,
        1,
    )
    .unwrap()
    .chromaticity
    .unwrap();
    // D65 (0.1978, 0.4683) at 0.001 per cell.
    assert_eq!(occupied(&ch.counts, size), vec![(468, 197, 10)]);
    assert_eq!((ch.undefined, ch.outside), (2, 0));
}

#[test]
fn the_scopes_are_the_same_at_one_and_seven_threads() {
    let src = fixture(PNG_SDR);
    let spec = ScopeSpec {
        waveform: Some(WaveformSpec {
            columns: 1028,
            levels: 256,
            planes: WaveformPlanes::LumaAndChannels,
        }),
        vectorscope: Some(VectorscopeSpec {
            size: 256,
            matrix: YCbCrMatrix::Bt709,
            extent: 0.5,
        }),
        chromaticity: Some(ChromaticitySpec { size: 256 }),
    };
    for stride in [1, 3] {
        let at = |threads| scopes_of_file(&src, spec.clone(), threads, stride);
        let one = at(1).unwrap();
        assert_eq!(one, at(7).unwrap(), "stride {stride}");
        // Every column of the waveform adds up to its pixels (no weights;
        // transparent pixels left out, so at most the column's height).
        let wf = one.waveform.unwrap();
        let luma = wf.luma.unwrap();
        let total: u64 = luma.iter().sum();
        let vs = one.vectorscope.unwrap();
        assert_eq!(total, vs.counts.iter().sum::<u64>() + vs.outside);
        let ch = one.chromaticity.unwrap();
        assert_eq!(
            total,
            ch.counts.iter().sum::<u64>() + ch.outside + ch.undefined
        );
    }
}

/// Validate a `Measure` through the conversion request's own knob check
/// (the graph `Measure` node validates at plan time; this is the request
/// validation path that names `measure.scopes.…`).
fn validate_scopes(m: Measure) -> Result<(), PixlError> {
    let sink = std::env::temp_dir().join("pixl-engine-tests-scopes-never.png");
    let req = ConvertRequest {
        source: Source::Path(fixture(PNG_SDR)),
        sink: Sink::Path(sink.to_string_lossy().into_owned()),
        input: InputFormat::Png,
        resize: Resize::None,
        resampler: Resampler::Lanczos3,
        pixel: PixelSpec::keep(),
        encode: Encode::Png {
            compression: PngCompression::Fast,
            filter: PngFilter::NoFilter,
        },
        metadata: MetadataPolicy::preserve_all(),
        color: ColorPolicy::Preserve,
        raw: None,
        upscaler: None,
        grade: None,
        dither: Dither::None,
        hdr: None,
        threads: 4,
        limits: None,
        framing: None,
        region: None,
        inspect: None,
        overlays: None,
        enhance: None,
        lens: None,
        retouch: None,
        output_sharpen: None,
        measure: Some(m),
        sdr: None,
        gain_map: None,
        cancel: None,
        sessions: Vec::new(),
        decode_reduce: None,
    };
    pixl_engine::convert(req).map(|_| ())
}

#[test]
fn every_scope_knob_is_refused_by_name() {
    let refused = |m: Measure| field_of(validate_scopes(m).map_err(bare_error));
    let enc = AnalysisDomain::Encoded;
    let base = || measure(MeasureAt::Output, enc, None);
    let none = ScopeSpec {
        waveform: None,
        vectorscope: None,
        chromaticity: None,
    };
    assert_eq!(
        refused(Measure {
            scopes: Some(none.clone()),
            ..base()
        }),
        "measure.scopes"
    );
    assert_eq!(
        refused(Measure {
            scopes: Some(waveform(0, 16, WaveformPlanes::Luma)),
            ..base()
        }),
        "measure.scopes.waveform.columns"
    );
    assert_eq!(
        refused(Measure {
            scopes: Some(waveform(4, 1, WaveformPlanes::Luma)),
            ..base()
        }),
        "measure.scopes.waveform.levels"
    );
    assert_eq!(
        refused(Measure {
            scopes: Some(waveform(8192, 4096, WaveformPlanes::Luma)),
            ..base()
        }),
        "measure.scopes.waveform.levels",
        "past 2²⁴ cells"
    );
    let vs = |size, matrix, extent| ScopeSpec {
        vectorscope: Some(VectorscopeSpec {
            size,
            matrix,
            extent,
        }),
        ..none.clone()
    };
    assert_eq!(
        refused(Measure {
            scopes: Some(vs(1, YCbCrMatrix::Bt709, 0.5)),
            ..base()
        }),
        "measure.scopes.vectorscope.size"
    );
    assert_eq!(
        refused(Measure {
            scopes: Some(vs(2048, YCbCrMatrix::Bt709, 0.5)),
            ..base()
        }),
        "measure.scopes.vectorscope.size"
    );
    assert_eq!(
        refused(Measure {
            scopes: Some(vs(16, YCbCrMatrix::Identity, 0.5)),
            ..base()
        }),
        "measure.scopes.vectorscope.matrix"
    );
    for extent in [0.0, -0.5, f32::NAN, f32::INFINITY] {
        assert_eq!(
            refused(Measure {
                scopes: Some(vs(16, YCbCrMatrix::Bt709, extent)),
                ..base()
            }),
            "measure.scopes.vectorscope.extent"
        );
    }
    let ch = |size| ScopeSpec {
        chromaticity: Some(ChromaticitySpec { size }),
        ..none.clone()
    };
    assert_eq!(
        refused(Measure {
            domain: AnalysisDomain::Linear,
            scopes: Some(ch(1)),
            ..measure(MeasureAt::Output, AnalysisDomain::Linear, None)
        }),
        "measure.scopes.chromaticity.size"
    );
    assert_eq!(
        refused(Measure {
            scopes: Some(ch(64)),
            ..base()
        }),
        "measure.scopes.chromaticity"
    );
    // A waveform wider than the frame is refused when it measures the frame
    // (the grid width is an evaluation-time fact).
    let (node, resources) = pixels(8, 8, 3, vec![100; 8 * 8 * 3]);
    assert_eq!(
        field_of(
            run_measure(
                vec![node],
                Uid(1),
                Measure {
                    scopes: Some(waveform(9, 16, WaveformPlanes::Luma)),
                    ..measure(MeasureAt::Working, AnalysisDomain::Linear, None)
                },
                4,
                None,
                None,
                resources,
            )
            .map_err(bare_error)
        ),
        "measure.scopes.waveform.columns",
        "wider than the frame"
    );
}

#[test]
fn a_cancelled_scope_returns_cancelled() {
    let token = CancelToken::new();
    token.cancel();
    let (node, resources) = pixels(8, 8, 3, vec![100; 8 * 8 * 3]);
    let r = run_measure(
        vec![node],
        Uid(1),
        measure(
            MeasureAt::Working,
            AnalysisDomain::Linear,
            Some(waveform(8, 16, WaveformPlanes::Luma)),
        ),
        4,
        None,
        Some(token),
        resources,
    );
    assert!(matches!(r, Err(PixlError::Cancelled { .. })), "{r:?}");
}

/// A barrel correction (no gain, no CA) that leaves pixels with no picture
/// behind them, cropped away or cleared.
fn barrel(outside: Outside) -> LensCorrection {
    LensCorrection {
        distortion: Some(Distortion {
            model: DistortionModel::Poly3 { k1: -0.05 },
            geometry: LensGeometry {
                centre: Point { x: 0.5, y: 0.5 },
                unit: RadiusUnit::HalfDiagonal,
            },
            amount: 1.0,
            scale: 1.0,
        }),
        lateral_ca: None,
        vignetting: None,
        outside: Some(outside),
        resampler: Some(Resampler::Lanczos3),
        flat_field: None,
    }
}

fn scopes_through_lens(
    png_bytes: Vec<u8>,
    outside: Outside,
    spec: ScopeSpec,
    threads: u32,
) -> Result<(RenderReport, ImageStats), PixlError> {
    let mut files = HashMap::new();
    files.insert("src".to_string(), Arc::new(png_bytes));
    let mut resources = empty_resources();
    resources.files = files;
    let decode = Uid(1);
    let lens = Uid(2);
    let nodes = vec![
        Node {
            uid: decode,
            name: "decode".into(),
            kind: NodeKind::DecodeFile(DecodeFile {
                source: FileSource::Key("src".into()),
                input: InputFormat::Png,
                colour: SourceColour::Stated {
                    space: ColorSpaceRef::Srgb,
                },
                gain_map: None,
                scale: DecodeScale::Full,
            }),
            curves: Vec::new(),
            inputs: Vec::new(),
        },
        Node {
            uid: lens,
            name: "lens".into(),
            kind: NodeKind::LensCorrection(LensNode {
                lens: barrel(outside),
                channels: 3,
            }),
            curves: Vec::new(),
            inputs: vec![Input {
                port: "image".into(),
                from: decode,
            }],
        },
    ];
    run_measure(
        nodes,
        lens,
        Measure {
            stride: 1,
            ..measure(MeasureAt::Working, AnalysisDomain::Linear, Some(spec))
        },
        threads,
        None,
        None,
        resources,
    )
    .map_err(bare_error)
}

#[test]
fn through_a_lens_the_scopes_read_the_corrected_frame() {
    // A mid-grey opaque RGBA frame, 200 × 120.
    let (w, h) = (200u32, 120u32);
    let data: Vec<u8> = (0..w * h).flat_map(|_| [128u8, 128, 128, 255]).collect();
    let source = png(w, h, 4, data);
    let spec = |columns| ScopeSpec {
        waveform: Some(WaveformSpec {
            columns,
            levels: 64,
            planes: WaveformPlanes::Luma,
        }),
        vectorscope: Some(VectorscopeSpec {
            size: 32,
            matrix: YCbCrMatrix::Bt709,
            extent: 0.5,
        }),
        chromaticity: None,
    };

    // Cropped: the corrected frame is narrower than the source, and the
    // waveform's columns are bounded by its width, not the source's.
    let (report, stats) = scopes_through_lens(source.clone(), Outside::Crop, spec(1), 4).unwrap();
    let fw = stats.width;
    assert!(fw < w, "the crop narrows the frame ({fw} of {w})");
    let lens_rect = report
        .nodes
        .iter()
        .find(|n| n.kind == "LensCorrection")
        .and_then(|n| n.rect)
        .expect("the lens node has a frame");
    assert_eq!(
        (lens_rect.width, lens_rect.height),
        (stats.width, stats.height)
    );
    let (_, through) = scopes_through_lens(source.clone(), Outside::Crop, spec(fw), 4).unwrap();
    let wf = through.scopes.unwrap().waveform.unwrap();
    let luma = wf.luma.unwrap();
    for c in 0..fw as usize {
        let column: u64 = (0..64).map(|l| luma[l * fw as usize + c]).sum();
        assert_eq!(column, stats.height as u64, "column {c} holds its pixels");
    }
    assert_eq!(
        field_of(
            scopes_through_lens(source.clone(), Outside::Crop, spec(fw + 1), 4).map_err(bare_error)
        ),
        "measure.scopes.waveform.columns",
        "one column more than the corrected frame"
    );

    // Cleared: the frame keeps its size, and the pixels with no picture
    // behind them count in no scope.
    let (_, stats) = scopes_through_lens(source, Outside::Transparent, spec(w), 4).unwrap();
    assert_eq!((stats.width, stats.height), (w, h));
    assert!(
        stats.pixels_measured < (w * h) as u64,
        "the cleared corners are left out"
    );
    let scopes = stats.scopes.unwrap();
    let wf_total: u64 = scopes.waveform.unwrap().luma.unwrap().iter().sum();
    assert_eq!(wf_total, stats.pixels_measured);
    let vs = scopes.vectorscope.unwrap();
    assert_eq!(
        vs.counts.iter().sum::<u64>() + vs.outside,
        stats.pixels_measured
    );
}
