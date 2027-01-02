//! The master on a graph (`graph::lower::master`): a timeline's frames go
//! through the nodes `convert` runs, with one stated curve a clip, and the
//! pass that measures a clip's light.

use std::collections::HashMap;
use std::sync::Arc;

use pixl_engine::graph::lower::master::{
    GraphMaster, GraphMasterOut, LightPass, graph_with_master, measure_light,
};
use pixl_engine::graph::lower::timeline::{graph_from_timeline_with, still_key};
use pixl_engine::graph::{
    Graph, Placement, RenderRequest, RenderSpan, Resources, Uid, Value, render,
};
use pixl_engine::*;

const WHITE: f64 = 203.0;
const WIDTH: u32 = 8;
const HEIGHT: u32 = 2;

/// SMPTE ST 2084's inverse EOTF, as 16-bit full-range code.
fn pq_code(nits: f64) -> u16 {
    let (m1, m2) = (2610.0 / 16384.0, 2523.0 / 4096.0 * 128.0);
    let (c1, c2, c3) = (
        3424.0 / 4096.0,
        2413.0 / 4096.0 * 32.0,
        2392.0 / 4096.0 * 32.0,
    );
    let y = (nits / 10_000.0f64).powf(m1);
    (((c1 + c2 * y) / (1.0 + c3 * y)).powf(m2) * 65535.0).round() as u16
}

/// SMPTE ST 2084's EOTF of a 16-bit code, in cd/m².
fn pq_nits(code: u16) -> f64 {
    let (m1, m2) = (2610.0 / 16384.0, 2523.0 / 4096.0 * 128.0);
    let (c1, c2, c3) = (
        3424.0 / 4096.0,
        2413.0 / 4096.0 * 32.0,
        2392.0 / 4096.0 * 32.0,
    );
    let p = (f64::from(code) / 65535.0f64).powf(1.0 / m2);
    10_000.0 * ((p - c1).max(0.0) / (c2 - c3 * p)).powf(1.0 / m1)
}

/// The codes of a `WIDTH` × `HEIGHT` grey picture whose columns have the
/// light `columns` states.
fn codes(columns: [f64; WIDTH as usize]) -> Vec<u16> {
    (0..HEIGHT)
        .flat_map(|_| columns)
        .flat_map(|nits| [pq_code(nits); 3])
        .collect()
}

const PQ: Cicp = Cicp {
    primaries: 9,
    transfer: 16,
    matrix: 0,
    full_range: true,
};

fn still(columns: [f64; WIDTH as usize]) -> Arc<Image> {
    Arc::new(Image {
        width: WIDTH,
        height: HEIGHT,
        channels: 3,
        depth: Depth::Sixteen,
        data: codes(columns)
            .iter()
            .flat_map(|c| c.to_ne_bytes())
            .collect(),
        meta: Meta {
            cicp: Some(PQ),
            ..Meta::default()
        },
    })
}

/// The same picture as [`still`], as a PNG with a `cICP` chunk.
fn png_file(columns: [f64; WIDTH as usize]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut encoder = png::Encoder::new(&mut out, WIDTH, HEIGHT);
    encoder.set_color(png::ColorType::Rgb);
    encoder.set_depth(png::BitDepth::Sixteen);
    let mut writer = encoder.write_header().unwrap();
    writer
        .write_chunk(
            png::chunk::ChunkType(*b"cICP"),
            &[PQ.primaries, PQ.transfer, PQ.matrix, 1],
        )
        .unwrap();
    let data: Vec<u8> = codes(columns)
        .iter()
        .flat_map(|c| c.to_be_bytes())
        .collect();
    writer.write_image_data(&data).unwrap();
    writer.finish().unwrap();
    out
}

fn second(ticks: i64) -> Time {
    Time::seconds(Rational::new(ticks, 1).unwrap())
}

/// A timeline of one still clip a second long for each of `pictures`, and
/// the stills it names.
fn timeline(pictures: &[[f64; WIDTH as usize]]) -> (Timeline, Resources) {
    let mut stills = HashMap::new();
    let clips = pictures
        .iter()
        .enumerate()
        .map(|(i, &columns)| {
            stills.insert(still_key(0, i), still(columns));
            Clip {
                name: String::new(),
                source: ClipSource::Still(RasterRef::PngBytes(Vec::new())),
                start: second(i as i64),
                duration: second(1),
                trim_start: second(0),
                speed: Speed::Constant(Rational::new(1, 1).unwrap()),
                between: Between::Asked,
                reverse: false,
                freeze_at: None,
                opacity: Param::Constant(1.0),
                offset: Param::Constant([0.0, 0.0]),
                transition_in: None,
                transition_out: None,
            }
        })
        .collect();
    let timeline = Timeline {
        width: WIDTH,
        height: HEIGHT,
        fps: FrameRate::FPS_24,
        video_tracks: vec![VideoTrack {
            name: "v".into(),
            disabled: false,
            grade: None,
            clips,
        }],
        audio_tracks: Vec::new(),
    };
    let resources = Resources {
        stills,
        ..Resources::empty()
    };
    (timeline, resources)
}

/// The `"image"` output's colour samples at `at`.
fn frame(graph: &Graph, resources: &Resources, at: Time) -> Vec<f32> {
    let report = render(RenderRequest {
        graph: graph.clone().into(),
        outputs: vec!["image".into()],
        at,
        span: RenderSpan::Instant,
        roi: None,
        scale: Rational { num: 1, den: 1 },
        placement: Placement::Cpu,
        threads: Threads::Scoped(2),
        limits: None,
        cancel: None,
        cache: None,
        resources: resources.clone(),
    })
    .unwrap();
    let Value::Image(image) = &report.outputs[0].1 else {
        panic!("expected an image");
    };
    image.rgb.cpu().unwrap().to_vec()
}

/// `convert` of the same picture under the master, as float samples.
fn converted(columns: [f64; WIDTH as usize], ceiling: Ceiling, peak: f32, reach: f32) -> Vec<f32> {
    let done = convert(ConvertRequest {
        source: Source::Bytes(png_file(columns)),
        sink: Sink::Bytes,
        input: InputFormat::Png,
        resize: Resize::None,
        resampler: Resampler::Lanczos3,
        pixel: PixelSpec {
            depth: Some(Depth::F32),
            ..PixelSpec::keep()
        },
        encode: Encode::Pixels {
            sample: PixelSample::F32,
        },
        metadata: MetadataPolicy::preserve_all(),
        colour: ColourPolicy::Master {
            headroom: true,
            peak: MasterPeak::Nits(peak),
            ceiling: Some(ceiling),
            reach: MasterReach::Stated(reach),
            look: RawLook::Colorimetric,
            float: MasterFloat::LinearPixlRgb,
            companion: None,
        },
        raw: None,
        upscaler: None,
        grade: None,
        dither: Dither::None,
        hdr: None,
        threads: 2,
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
    })
    .unwrap();
    let Written::Bytes(bytes) = done.written else {
        panic!("expected bytes");
    };
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect()
}

const RAMP: [f64; 8] = [10.0, 100.0, 203.0, 300.0, 500.0, 800.0, 1000.0, 2000.0];

fn master(peak_nits: f32, out: GraphMasterOut) -> GraphMaster {
    GraphMaster {
        look: RawLook::Colorimetric,
        peak_nits,
        reach: 1.0,
        out,
    }
}

#[test]
fn a_timelines_frame_through_the_master_is_converts() {
    let ceiling = Ceiling::Nits(600.0);
    let (t, resources) = timeline(&[RAMP]);
    let stated = master(1000.0, GraphMasterOut::Linear { ceiling });
    let graph = graph_from_timeline_with(&t, Uid(1), None, Some(&stated)).unwrap();
    let got = frame(&graph, &resources, second(0));
    let want = converted(RAMP, ceiling, 1000.0, 1.0);
    assert_eq!(got.len(), want.len());
    for (g, w) in got.iter().zip(&want) {
        assert!((g - w).abs() <= 1e-5 * w.abs().max(1.0), "{g} against {w}");
    }
    // The ceiling did something: 2000 cd/m² is held to 600.
    let top = got.iter().fold(0.0f32, |a, &v| a.max(v));
    assert!(f64::from(top) * WHITE <= 600.5, "{top}");
}

#[test]
fn no_master_stated_is_the_graph_as_it_was() {
    let (t, resources) = timeline(&[RAMP]);
    let graph = graph_from_timeline_with(&t, Uid(1), None, None).unwrap();
    let got = frame(&graph, &resources, second(0));
    for (i, v) in got
        .as_chunks::<3>()
        .0
        .iter()
        .take(WIDTH as usize)
        .enumerate()
    {
        let want = pq_nits(pq_code(RAMP[i])) / WHITE;
        assert!(
            (f64::from(v[0]) - want).abs() <= 2e-3 * want,
            "{v:?} {want}"
        );
    }
}

#[test]
fn frames_of_different_peaks_get_one_curve() {
    let bright = [500.0, 500.0, 500.0, 500.0, 4000.0, 4000.0, 4000.0, 4000.0];
    let dim = [500.0, 500.0, 500.0, 500.0, 50.0, 50.0, 50.0, 50.0];
    let (t, resources) = timeline(&[bright, dim]);
    let stated = master(4000.0, GraphMasterOut::Sdr);
    let graph = graph_from_timeline_with(&t, Uid(1), None, Some(&stated)).unwrap();
    let a = frame(&graph, &resources, second(0));
    let b = frame(&graph, &resources, second(1));
    // The 500 cd/m² columns: one value, rolled off to white or below.
    assert_eq!(a[..12], b[..12]);
    assert!(a[0] <= 1.0 && a[0] > 0.5, "{}", a[0]);
}

#[test]
fn the_measured_light_of_a_ramp_is_its_value() {
    let low = [1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0];
    let (t, resources) = timeline(&[low, RAMP]);
    let graph = graph_from_timeline_with(&t, Uid(1), None, None).unwrap();
    let pass = |times: Vec<Time>| {
        measure_light(LightPass {
            graph: graph.clone(),
            output: "image".into(),
            look: RawLook::Colorimetric,
            times,
            scale: Rational { num: 1, den: 1 },
            placement: Placement::Cpu,
            threads: Threads::Scoped(2),
            limits: None,
            cancel: None,
            cache: None,
            resources: resources.clone(),
        })
    };
    // Grey: the largest channel is the grey itself, in any primaries.
    let mean = |c: [f64; 8]| c.iter().map(|&n| pq_nits(pq_code(n))).sum::<f64>() / 8.0;
    let light = pass(vec![second(0), second(1)]).unwrap();
    let want_cll = pq_nits(pq_code(2000.0));
    let want_fall = mean(RAMP).max(mean(low));
    let near = |got: f32, want: f64| (f64::from(got) - want).abs() <= 2e-3 * want;
    assert!(near(light.max_cll_nits, want_cll), "{light:?} {want_cll}");
    assert!(
        near(light.max_fall_nits, want_fall),
        "{light:?} {want_fall}"
    );
    match pass(Vec::new()) {
        Err(PixlError::InvalidRequest { field, .. }) => assert_eq!(field, "times"),
        other => panic!("{other:?}"),
    }
}

#[test]
fn a_master_is_refused_by_field() {
    let (t, _) = timeline(&[RAMP]);
    let graph = graph_from_timeline_with(&t, Uid(1), None, None).unwrap();
    let ok = master(1000.0, GraphMasterOut::Sdr);
    let low = GraphMasterOut::Pq {
        ceiling: Ceiling::Nits(100.0),
    };
    for (stated, output, field) in [
        (ok, "sound", "output"),
        (
            master(0.0, GraphMasterOut::Sdr),
            "image",
            "master.peak_nits",
        ),
        (GraphMaster { reach: 0.5, ..ok }, "image", "master.reach"),
        (master(1000.0, low), "image", "master.out.ceiling"),
        (
            GraphMaster {
                look: RawLook::Pixl { version: 9 },
                ..ok
            },
            "image",
            "master.look",
        ),
    ] {
        match graph_with_master(graph.clone(), output, Uid(2), &stated) {
            Err(PixlError::InvalidRequest { field: f, .. }) => assert_eq!(f, field),
            other => panic!("{field}: {other:?}"),
        }
    }
}
