//! Contracts of the convert lowering and the graph nodes under it: alpha
//! never enters a layer's mix (item 7), a region is the full render cut,
//! `Dissolve` chooses per pixel, a `Scale` is of the decoded frame, and the
//! plane nodes' values. Every expectation is a closed form, never PIXL's own
//! output.

use pixl_engine::graph::nodes::composite::{Composite, LayerMix};
use pixl_engine::graph::nodes::document::adjustment::Adjustment;
use pixl_engine::graph::nodes::pipeline::gamut_compression::{
    GamutCompression, GamutCompressionTarget,
};
use pixl_engine::graph::nodes::pipeline::raw_noise::RawNoise;
use pixl_engine::graph::*;
// The layout module has a `Placement` too.
use pixl_engine::graph::Placement;
use pixl_engine::*;
use std::io::Cursor;
use std::path::PathBuf;

fn png_bytes(w: u32, h: u32, colour: png::ColorType, data: &[u8], cicp: [u8; 4]) -> Vec<u8> {
    let mut out = Vec::new();
    {
        let mut enc = png::Encoder::new(&mut out, w, h);
        enc.set_color(colour);
        enc.set_depth(
            match data.len() as u32 / (w * h * colour.samples() as u32) {
                2 => png::BitDepth::Sixteen,
                _ => png::BitDepth::Eight,
            },
        );
        enc.write_header().unwrap().write_image_data(data).unwrap();
    }
    let tail = out.split_off(8 + 25);
    let mut chunk = (cicp.len() as u32).to_be_bytes().to_vec();
    chunk.extend_from_slice(b"cICP");
    chunk.extend_from_slice(&cicp);
    let mut crc = flate2::Crc::new();
    crc.update(b"cICP");
    crc.update(&cicp);
    chunk.extend_from_slice(&crc.sum().to_be_bytes());
    out.extend_from_slice(&chunk);
    out.extend_from_slice(&tail);
    out
}

const SRGB: [u8; 4] = [1, 13, 0, 1];
const PQ: [u8; 4] = [9, 16, 0, 1];

fn request(source: Vec<u8>) -> ConvertRequest {
    ConvertRequest {
        source: Source::Bytes(source),
        sink: Sink::Bytes,
        input: InputFormat::Png,
        resize: Resize::None,
        resampler: Resampler::Lanczos3,
        pixel: PixelSpec::keep(),
        encode: Encode::Png {
            compression: PngCompression::Fast,
            filter: PngFilter::NoFilter,
        },
        metadata: MetadataPolicy::preserve_all(),
        colour: ColourPolicy::Preserve,
        raw: None,
        upscaler: None,
        grade: None,
        dither: Dither::None,
        hdr: None,
        threads: 3,
        limits: None,
        framing: None,
        region: None,
        inspect: None,
        overlays: None,
        enhance: None,
        lens: None,
        retouch: None,
        output_sharpen: None,
        measure: None,
        sdr: None,
        gain_map: None,
        cancel: None,
        sessions: Vec::new(),
        decode_reduce: None,
    }
}

fn run(request: ConvertRequest) -> ConvertGraphReport {
    pixl_engine::graph::lower::convert::render_convert_request(request).unwrap()
}

fn bytes(report: &ConvertGraphReport) -> &[u8] {
    match &report.written {
        Written::Bytes(b) => b,
        Written::File { .. } => panic!("a bytes sink"),
    }
}

/// `(width, height, samples)` of a PNG, 16-bit samples as values.
fn decoded(png: &[u8]) -> (u32, u32, Vec<u16>) {
    let mut reader = png::Decoder::new(Cursor::new(png)).read_info().unwrap();
    let mut buf = vec![0u8; reader.output_buffer_size().unwrap()];
    let f = reader.next_frame(&mut buf).unwrap();
    buf.truncate(f.buffer_size());
    let samples = match f.bit_depth {
        png::BitDepth::Sixteen => buf
            .as_chunks::<2>()
            .0
            .iter()
            .map(|p| u16::from_be_bytes([p[0], p[1]]))
            .collect(),
        _ => buf.iter().map(|&v| u16::from(v)).collect(),
    };
    (f.width, f.height, samples)
}

fn exposure(stops: f32) -> GradeStage {
    GradeStage {
        space: GradeSpace::LinearWorking,
        ops: vec![GradeOp::Primary(Primary {
            exposure: stops,
            ..Primary::IDENTITY
        })],
    }
}

fn layer(enabled: bool, opacity: f32, mode: BlendMode, stops: f32) -> GradeLayer {
    GradeLayer {
        name: "l".into(),
        enabled,
        opacity,
        mask: None,
        blend: Blend {
            mode,
            space: GradeSpace::LinearWorking,
        },
        stages: vec![exposure(stops)],
    }
}

fn measure(at: MeasureAt) -> Measure {
    Measure {
        at,
        domain: AnalysisDomain::Linear,
        bins: 16,
        percentiles: vec![50.0],
        clip_low: 0.0,
        clip_high: 1.0,
        hue_bins: 6,
        stride: 1,
        transparent: TransparentPixels::Include,
        noise: false,
        scopes: None,
    }
}

fn gradient(w: u32, h: u32) -> Vec<u8> {
    png_bytes(
        w,
        h,
        png::ColorType::Rgb,
        &(0..w * h * 3).map(|v| (v % 251) as u8).collect::<Vec<_>>(),
        SRGB,
    )
}

/// Item 7: a layer at opacity 0.5 over a half-transparent picture leaves its
/// alpha alone and mixes the colour half way, in linear light:
/// `1.5 · v` for one stop up.
#[test]
fn a_grade_layer_mixes_colour_only() {
    let px = [64u8, 128, 32, 128];
    let source = png_bytes(2, 2, png::ColorType::Rgba, &px.repeat(4), SRGB);
    let mut r = request(source);
    r.pixel.depth = Some(Depth::Sixteen);
    r.grade = Some(Grade {
        layers: vec![layer(true, 0.5, BlendMode::Normal, 1.0)],
    });
    let (_, _, out) = decoded(bytes(&run(r)));
    let eotf = |v: f64| match v <= 0.04045 {
        true => v / 12.92,
        false => ((v + 0.055) / 1.055).powf(2.4),
    };
    let oetf = |v: f64| match v <= 0.003_130_8 {
        true => v * 12.92,
        false => 1.055 * v.powf(1.0 / 2.4) - 0.055,
    };
    for (c, &v) in px[..3].iter().enumerate() {
        let want = oetf(1.5 * eotf(f64::from(v) / 255.0)) * 65535.0;
        assert!(
            (f64::from(out[c]) - want).abs() <= 8.0,
            "channel {c}: {} vs {want}",
            out[c]
        );
    }
    assert_eq!(out[3], 128 * 257);
}

/// A measurement widens the sink's input to the whole frame; the file is
/// still the region.
#[test]
fn a_measured_region_writes_the_region() {
    let mut r = request(gradient(16, 8));
    r.region = Some(Region {
        x: 2,
        y: 1,
        width: 5,
        height: 3,
        margin: 0,
    });
    let full = decoded(&gradient(16, 8)).2;
    r.measure = Some(measure(MeasureAt::Working));
    let (w, h, out) = decoded(bytes(&run(r)));
    assert_eq!((w, h), (5, 3));
    let cut: Vec<u16> = (1..4)
        .flat_map(|y| full[(y * 16 + 2) * 3..(y * 16 + 7) * 3].to_vec())
        .collect();
    assert_eq!(out, cut);
}

/// `x = 996` of 1000 at 0.1 rounds to the output's width; the edge column
/// stands.
#[test]
fn a_region_at_the_far_edge_of_a_reduction_keeps_a_pixel() {
    let mut r = request(gradient(1000, 10));
    r.resize = Resize::Scale { factor: 0.1 };
    r.region = Some(Region {
        x: 996,
        y: 0,
        width: 4,
        height: 10,
        margin: 0,
    });
    let (w, h, _) = decoded(bytes(&run(r)));
    assert_eq!((w, h), (1, 1));
}

#[test]
fn scale_is_of_the_reduced_decode() {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/images/jpeg_test.jpeg");
    let jpeg = std::fs::read(path).unwrap();
    let info = probe(Source::Bytes(jpeg.clone())).unwrap();
    let mut r = request(jpeg);
    r.input = InputFormat::Jpeg;
    r.decode_reduce = Some(DecodeReduce::Half);
    r.resize = Resize::Scale { factor: 0.5 };
    let (w, h, _) = decoded(bytes(&run(r)));
    let want = |side: u32| (f64::from(side.div_ceil(2)) * 0.5).round() as u32;
    assert_eq!((w, h), (want(info.width), want(info.height)));
}

#[test]
fn a_disabled_sdr_layer_is_not_applied() {
    let source = png_bytes(
        4,
        4,
        png::ColorType::Rgb,
        &[0x60u8, 0x00, 0x70, 0x00, 0x50, 0x00].repeat(16),
        PQ,
    );
    let with = |grade: Option<Grade>| {
        let mut r = request(source.clone());
        r.pixel.depth = Some(Depth::Sixteen);
        r.hdr = Some(HdrWorking {
            reference_white_nits: 203.0,
            peak_nits: 1000.0,
            limit: HdrLimit::Clip,
        });
        r.sdr = Some(SdrRendition {
            to: ColourSpaceRef::Srgb,
            operator: ToneMapOperator::Clip,
            mode: ToneMapMode::PerChannel,
            source_peak_nits: 1000.0,
            target_peak_nits: 203.0,
            gamut: GamutMap::Clip,
            intent: RenderingIntent::RelativeColorimetric,
            black_point_compensation: false,
            grade,
        });
        bytes(&run(r)).to_vec()
    };
    let off = Grade {
        layers: vec![
            layer(false, 1.0, BlendMode::Normal, 2.0),
            layer(true, 0.0, BlendMode::Normal, 2.0),
        ],
    };
    assert_eq!(with(Some(off)), with(None));
}

/// A PQ remaster to 1000 cd/m² is a picture with headroom: a measurement
/// ranges to `1000 / 203`.
#[test]
fn a_remaster_states_its_headroom() {
    let source = png_bytes(
        4,
        4,
        png::ColorType::Rgb,
        &[0xc0u8, 0x00, 0xc0, 0x00, 0xc0, 0x00].repeat(16),
        PQ,
    );
    let mut r = request(source);
    r.pixel.depth = Some(Depth::Sixteen);
    r.colour = ColourPolicy::ToneMap {
        to: ColourSpaceRef::Rec2100Pq,
        operator: ToneMapOperator::Clip,
        mode: ToneMapMode::PerChannel,
        source_peak: Peak::Nits(4000.0),
        target_peak_nits: 1000.0,
        gamut: GamutMap::Clip,
        intent: RenderingIntent::RelativeColorimetric,
        black_point_compensation: false,
    };
    r.measure = Some(measure(MeasureAt::Working));
    let report = run(r);
    let stats = report
        .render
        .outputs
        .iter()
        .find_map(|(n, v)| match v {
            Value::Measurement(m) if n == "measure" => m.downcast_ref::<ImageStats>(),
            _ => None,
        })
        .unwrap();
    assert!(
        (stats.range_max - 1000.0 / 203.0).abs() < 1e-4,
        "{}",
        stats.range_max
    );
}

#[test]
fn a_plane_inspection_reads_pixel_channels_as_the_planes() {
    let mut r = request(gradient(8, 8));
    r.metadata = MetadataPolicy::strip_all();
    r.pixel.channels = Some(1);
    r.pixel.depth = Some(Depth::Sixteen);
    r.inspect = Some(Inspect::Headroom { stops: 1.0 });
    r.colour = ColourPolicy::Expand {
        to: ColourSpaceRef::Rec2100Pq,
        operator: ExpandOperator::Linear {
            sdr_white_nits: 203.0,
        },
        peak_nits: 1000.0,
        limit: HdrLimit::Clip,
    };
    let report = run(r);
    assert!(
        report
            .render
            .outputs
            .iter()
            .any(|(n, v)| n == "inspect" && matches!(v, Value::Plane(_)))
    );
}

#[test]
fn the_outputs_values_are_not_measured_as_light() {
    let mut r = request(gradient(8, 8));
    r.measure = Some(measure(MeasureAt::Output));
    match pixl_engine::graph::lower::convert::render_convert_request(r) {
        Err(PixlError::InvalidRequest { field, .. }) => assert_eq!(field, "measure.domain"),
        other => panic!("{other:?}"),
    }
}

// ── graphs ──

const W: u32 = 16;
const H: u32 = 12;

fn node(uid: u128, kind: NodeKind, inputs: &[(&str, u128)]) -> Node {
    Node {
        uid: Uid(uid),
        name: format!("n{uid}"),
        kind: kind.into(),
        curves: Vec::new(),
        inputs: inputs
            .iter()
            .map(|(port, from)| Input {
                port: port.to_string(),
                from: Uid(*from),
            })
            .collect(),
    }
}

fn kind(json: serde_json::Value) -> NodeKind {
    serde_json::from_value(json).unwrap()
}

fn solid(rgb: [f32; 3], alpha: f32) -> NodeKind {
    kind(serde_json::json!({"Solid": {
        "rect": {"x": 0, "y": 0, "width": W, "height": H},
        "rgb": rgb, "alpha": alpha,
        "colour": {"headroom_nits": null, "referred": "Display", "unbounded": false}
    }}))
}

fn request_of(
    nodes: Vec<Node>,
    out: u128,
    roi: Option<Rect>,
    limits: Option<Limits>,
) -> RenderRequest {
    RenderRequest {
        graph: std::sync::Arc::new(Graph {
            nodes,
            outputs: vec![Output {
                name: "out".into(),
                from: Uid(out),
            }],
        }),
        outputs: vec!["out".into()],
        at: Time::ZERO,
        span: RenderSpan::Instant,
        roi,
        scale: Rational { num: 1, den: 1 },
        placement: Placement::Cpu,
        threads: pixl_engine::Threads::Scoped(3),
        limits,
        cancel: None,
        cache: None,
        resources: Resources::empty(),
    }
}

fn image(nodes: Vec<Node>, out: u128, roi: Option<Rect>) -> (Vec<f32>, Option<Vec<f32>>) {
    let report = render(request_of(nodes, out, roi, None)).unwrap();
    match &report.outputs[0].1 {
        Value::Image(i) => (
            i.rgb.cpu().unwrap().to_vec(),
            i.alpha.as_ref().map(|a| a.cpu().unwrap().to_vec()),
        ),
        other => panic!("{other:?}"),
    }
}

const UNDER: [f32; 3] = [0.1, 0.2, 0.3];

/// SplitMix64 (Steele, Lea and Flood) of the pixel's index in the frame, its
/// top 24 bits as a fraction.
fn fraction(pixel: u64) -> f32 {
    let mut z = pixel.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    ((z ^ (z >> 31)) >> 40) as f32 / (1u32 << 24) as f32
}

/// At opacity 0.5 `Dissolve` takes the source whole where the pixel's
/// fraction is below 0.5 and keeps the backdrop elsewhere; a region is the
/// full render cut.
#[test]
fn dissolve_chooses_each_pixel() {
    let blend = Blend {
        mode: BlendMode::Dissolve,
        space: GradeSpace::LinearWorking,
    };
    let over = [0.2f32, 0.4, 0.6];
    let composite = NodeKind::Composite(Composite {
        blend: blend.clone(),
        opacity: 0.5,
    });
    let mix = NodeKind::LayerMix(LayerMix {
        blend: blend.clone(),
        opacity: 0.5,
    });
    // One stop up is `over`.
    let adjustment = NodeKind::Adjustment(Adjustment {
        layer: layer(true, 1.0, BlendMode::Normal, 1.0),
        opacity: 0.5,
        blend,
    });
    let graphs = [
        vec![
            node(1, solid(UNDER, 1.0), &[]),
            node(2, solid(over, 1.0), &[]),
            node(3, composite, &[("under", 1), ("over", 2)]),
        ],
        vec![
            node(1, solid(UNDER, 1.0), &[]),
            node(2, solid(over, 1.0), &[]),
            node(3, mix, &[("under", 1), ("over", 2)]),
        ],
        vec![
            node(1, solid(UNDER, 1.0), &[]),
            node(3, adjustment, &[("backdrop", 1)]),
        ],
    ];
    let want = |x: u32, y: u32| match fraction(u64::from(y * W + x)) < 0.5 {
        true => over,
        false => UNDER,
    };
    let roi = Rect::new(3, 2, 7, 5);
    for graph in graphs {
        let (full, _) = image(graph.clone(), 3, None);
        for y in 0..H {
            for x in 0..W {
                let at = ((y * W + x) * 3) as usize;
                for c in 0..3 {
                    assert!((full[at + c] - want(x, y)[c]).abs() < 1e-6, "{x},{y}");
                }
            }
        }
        let (cut, _) = image(graph, 3, Some(roi));
        for y in 0..roi.height {
            let at = (((y + 2) * W + 3) * 3) as usize;
            let row = (y * roi.width * 3) as usize;
            assert_eq!(cut[row..row + 21], full[at..at + 21]);
        }
    }
}

/// An adjustment that measures the picture it is given (Dehaze's light) is
/// given the whole of it: a region beside the brightest part is the full
/// render cut. One that reads only near each pixel, under a mask, changes what
/// it changes unmasked there and nothing else.
#[test]
fn an_adjustments_region_and_mask_are_the_full_render_cut() {
    let adjusted = |op: GradeOp| {
        NodeKind::Adjustment(Adjustment {
            layer: GradeLayer {
                stages: vec![GradeStage {
                    space: GradeSpace::LinearWorking,
                    ops: vec![op],
                }],
                ..layer(true, 1.0, BlendMode::Normal, 0.0)
            },
            opacity: 1.0,
            blend: Blend::NORMAL,
        })
    };
    let light = |x: i64| {
        kind(serde_json::json!({"Solid": {
            "rect": {"x": x, "y": 0, "width": 5, "height": H},
            "rgb": [0.9, 0.95, 1.0], "alpha": 1.0,
            "colour": {"headroom_nits": null, "referred": "Display", "unbounded": false}
        }}))
    };
    let over = NodeKind::Composite(Composite {
        blend: Blend::NORMAL,
        opacity: 1.0,
    });
    let picture = vec![
        node(1, solid(UNDER, 1.0), &[]),
        node(2, light(0), &[]),
        node(3, over.clone(), &[("under", 1), ("over", 2)]),
    ];
    let with = |more: Vec<Node>| picture.iter().cloned().chain(more).collect::<Vec<_>>();
    let at = |x: i64, y: i64| ((y * i64::from(W) + x) * 3) as usize;
    let dehaze = GradeOp::Dehaze(Dehaze {
        amount: 0.8,
        radius: 0.05,
        smoothing: None,
    });
    let graph = with(vec![node(4, adjusted(dehaze), &[("backdrop", 3)])]);
    let (full, _) = image(graph.clone(), 4, None);
    let roi = Rect::new(9, 3, 6, 5);
    let (cut, _) = image(graph, 4, Some(roi));
    for y in 0..5 {
        let row = (y * 6 * 3) as usize;
        assert_eq!(cut[row..row + 18], full[at(9, 3 + y)..][..18], "row {y}");
    }

    let blur = || GradeOp::GaussianBlur(GaussianBlur { sigma: 1.0 });
    let (bare, _) = image(picture.clone(), 3, None);
    let (all, _) = image(
        with(vec![node(4, adjusted(blur()), &[("backdrop", 3)])]),
        4,
        None,
    );
    let (masked, _) = image(
        with(vec![
            node(5, solid([0.0; 3], 1.0), &[]),
            node(
                6,
                kind(serde_json::json!({"Solid": {
                    "rect": {"x": 4, "y": 2, "width": 3, "height": 4},
                    "rgb": [1.0, 1.0, 1.0], "alpha": 1.0,
                    "colour": {"headroom_nits": null, "referred": "Display", "unbounded": false}
                }})),
                &[],
            ),
            node(7, over, &[("under", 5), ("over", 6)]),
            node(
                8,
                kind(serde_json::json!({"LumaToPlane": {}})),
                &[("image", 7)],
            ),
            node(4, adjusted(blur()), &[("backdrop", 3), ("mask", 8)]),
        ]),
        4,
        None,
    );
    for y in 0..i64::from(H) {
        for x in 0..i64::from(W) {
            let inside = (4..7).contains(&x) && (2..6).contains(&y);
            let want = if inside { &all } else { &bare };
            for c in 0..3 {
                let (got, want) = (masked[at(x, y) + c], want[at(x, y) + c]);
                assert!((got - want).abs() < 1e-6, "{x},{y}: {got} {want}");
            }
        }
    }
}

#[test]
fn a_layer_mix_keeps_the_unders_alpha() {
    let (rgb, alpha) = image(
        vec![
            node(1, solid(UNDER, 0.25), &[]),
            node(2, solid([0.3, 0.4, 0.5], 0.75), &[]),
            node(
                3,
                NodeKind::LayerMix(LayerMix {
                    blend: Blend::NORMAL,
                    opacity: 0.5,
                }),
                &[("under", 1), ("over", 2)],
            ),
        ],
        3,
        None,
    );
    for (got, want) in rgb[..3].iter().zip([0.2f32, 0.3, 0.4]) {
        assert!((got - want).abs() < 1e-6, "{got} vs {want}");
    }
    assert_eq!(alpha.unwrap()[0], 0.25);
}

/// A stated target runs the final guard at reach 1 as the measured run that
/// reported it did: a negative luminance does not pass through.
#[test]
fn a_stated_target_guards_at_reach_one() {
    let (rgb, _) = image(
        vec![
            node(1, solid([-0.5, -0.5, -0.5], 1.0), &[]),
            node(
                2,
                NodeKind::GamutCompression(GamutCompression {
                    target: GamutCompressionTarget::Stated {
                        primaries: [[0.64, 0.33], [0.30, 0.60], [0.15, 0.06]],
                    },
                    reach: MasterReach::Stated(1.0),
                }),
                &[("image", 1)],
            ),
        ],
        2,
        None,
    );
    assert!(rgb.iter().all(|&v| v >= 0.0), "{:?}", &rgb[..3]);
}

#[test]
fn raw_noise_holds_the_renders_limits() {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/raws/adobe_lossy_cfa.DNG");
    assert!(path.exists(), "missing fixture: sh tests/raws/fetch.sh");
    let noise = NodeKind::RawNoise(RawNoise {
        request: RawNoiseRequest {
            source: Source::Path(path.to_string_lossy().into_owned()),
            crop: DngCrop::ActiveArea,
            dng_opcodes: DngOpcodes::APPLY,
            noise: MosaicNoise::Measured,
            threads: 2,
            cancel: None,
            limits: None,
        },
    });
    let limits = Limits {
        max_pixels: 1000,
        max_side: 100_000,
    };
    match render(request_of(vec![node(1, noise, &[])], 1, None, Some(limits))) {
        Err(PixlError::TooLarge { limit, .. }) => assert_eq!(limit, 1000),
        other => panic!("{:?}", other.map(|_| ())),
    }
}

fn plane(nodes: Vec<Node>, out: u128, roi: Option<Rect>) -> (Rect, Vec<f32>) {
    let mut all = vec![node(1, solid(UNDER, 1.0), &[])];
    all.extend(nodes);
    let report = render(request_of(all, out, roi, None)).unwrap();
    match &report.outputs[0].1 {
        Value::Plane(p) => (p.rect, p.data.clone()),
        other => panic!("{other:?}"),
    }
}

/// A rectangle from x = 4 to 10.5 of 16 covers columns 4..10 wholly and
/// column 10 by half; every shaper after it follows its stated formula.
#[test]
fn plane_nodes_follow_their_formulas() {
    let rect = |x0: f32, x1: f32| {
        kind(serde_json::json!({"MaskRect": {"x0": x0, "y0": 0.0, "x1": x1, "y1": 1.0}}))
    };
    let a = || node(2, rect(0.25, 0.65625), &[("frame", 1)]);
    let b = || node(3, rect(0.5, 1.0), &[("frame", 1)]);
    let coverage_a = |x: u32| match x {
        4..=9 => 1.0f32,
        10 => 0.5,
        _ => 0.0,
    };
    let coverage_b = |x: u32| if x >= 8 { 1.0f32 } else { 0.0 };
    let check = |name: &str, got: &[f32], want: &dyn Fn(u32) -> f32| {
        for y in 0..H {
            for x in 0..W {
                let v = got[(y * W + x) as usize];
                assert!(
                    (v - want(x)).abs() < 1e-6,
                    "{name} at {x},{y}: {v} vs {}",
                    want(x)
                );
            }
        }
    };
    check("rect", &plane(vec![a()], 2, None).1, &coverage_a);
    type Formula = fn(f32, f32) -> f32;
    let combine: [(&str, Formula); 3] = [
        ("Add", |m, c| m + c - m * c),
        ("Subtract", |m, c| m * (1.0 - c)),
        ("Intersect", |m, c| m * c),
    ];
    for (mode, f) in combine {
        let op = kind(serde_json::json!({"PlaneCombine": {"mode": mode}}));
        let got = plane(
            vec![a(), b(), node(4, op, &[("base", 2), ("layer", 3)])],
            4,
            None,
        )
        .1;
        check(mode, &got, &|x| f(coverage_a(x), coverage_b(x)));
    }
    let shaped: [(serde_json::Value, fn(f32) -> f32); 4] = [
        (serde_json::json!({"PlaneInvert": {}}), |c| 1.0 - c),
        (
            serde_json::json!({"MaskFromPlane": {"invert": true}}),
            |c| 1.0 - c,
        ),
        (
            serde_json::json!({"PlaneOpacity": {"opacity": 0.25}}),
            |c| c * 0.25,
        ),
        (
            serde_json::json!({"PlaneContrast": {"contrast": 0.5}}),
            |c| (0.5 + (c - 0.5) / 0.5).clamp(0.0, 1.0),
        ),
    ];
    for (op, f) in shaped {
        let name = op.to_string();
        let nodes = vec![a(), node(4, kind(op), &[("plane", 2)])];
        check(&name, &plane(nodes, 4, None).1, &|x| f(coverage_a(x)));
    }
    // A shift of 1/32 of the 12 px shorter side is d = 0.375: c' = c +
    // d (max over the radius-1 disc − c), or the min inward.
    for shift in [1.0f32 / 32.0, -1.0 / 32.0] {
        let op = kind(serde_json::json!({"PlaneShift": {"shift": shift}}));
        let nodes = vec![a(), node(4, op, &[("plane", 2)])];
        let got = plane(nodes.clone(), 4, None).1;
        check("shift", &got, &|x| {
            let near = [x.saturating_sub(1), x, (x + 1).min(W - 1)].map(coverage_a);
            let b = match shift > 0.0 {
                true => near.into_iter().fold(0.0, f32::max),
                false => near.into_iter().fold(1.0, f32::min),
            };
            coverage_a(x) + 0.375 * (b - coverage_a(x))
        });
        let roi = Rect::new(3, 2, 9, 4);
        let (at, cut) = plane(nodes, 4, Some(roi));
        assert_eq!(at, roi);
        for y in 0..roi.height {
            let full = ((y + 2) * W + 3) as usize;
            let row = (y * roi.width) as usize;
            assert_eq!(cut[row..row + 9], got[full..full + 9]);
        }
    }
}
