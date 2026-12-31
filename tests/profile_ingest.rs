//! Embedded matrix-shaper ICC profiles, read through `DecodeFile
//! { colour: Embedded }`, held against Little CMS's own transform.
//!
//! The graph's ingest is internal (`cms::embedded_to_linear_f32` is
//! private now), so these tests check the observable contract: the linear
//! PixlRGB samples `DecodeFile` makes are Little CMS's transform of the
//! source codes into the working space, bit for bit, for every written
//! profile at 8 and 16 bits and for every profiled file in the corpus. The
//! eligibility formula is checked against lcms2's tags; which internal path
//! the engine chose is no longer observable from outside.

use pixl_engine::graph::lower::convert::{ConvertGraphReport, Written as GraphWritten};
use pixl_engine::graph::nodes::pipeline::decode_file::{DecodeFile, SourceGainMap};
use pixl_engine::graph::nodes::pipeline::source_metadata::SourceMetadata;
use pixl_engine::graph::nodes::pipeline::{DecodeScale, FileSource, SourceColour};
use pixl_engine::graph::{
    Graph, Node, NodeKind, Output, Placement, RenderRequest, RenderSpan, Resources, Uid, Value,
    render,
};
use pixl_engine::*;
use std::collections::HashMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;

fn d65() -> lcms2::CIExyY {
    lcms2::CIExyY {
        x: 0.3127,
        y: 0.3290,
        Y: 1.0,
    }
}

fn xy(x: f64, y: f64) -> lcms2::CIExyY {
    lcms2::CIExyY { x, y, Y: 1.0 }
}

fn p3() -> lcms2::CIExyYTRIPLE {
    lcms2::CIExyYTRIPLE {
        Red: xy(0.680, 0.320),
        Green: xy(0.265, 0.690),
        Blue: xy(0.150, 0.060),
    }
}

fn srgb_primaries() -> lcms2::CIExyYTRIPLE {
    lcms2::CIExyYTRIPLE {
        Red: xy(0.640, 0.330),
        Green: xy(0.300, 0.600),
        Blue: xy(0.150, 0.060),
    }
}

/// PixlRGB's primaries, as docs/pixlrgb/README.md defines them.
fn pixlrgb_primaries() -> lcms2::CIExyYTRIPLE {
    lcms2::CIExyYTRIPLE {
        Red: xy(0.7360, 0.2644),
        Green: xy(-0.3256, 1.3204),
        Blue: xy(0.1414, -0.0105),
    }
}

fn srgb_curve() -> lcms2::ToneCurve {
    lcms2::ToneCurve::new_parametric(4, &[2.4, 1.0 / 1.055, 0.055 / 1.055, 1.0 / 12.92, 0.04045])
        .unwrap()
}

fn gamma(g: f64) -> lcms2::ToneCurve {
    lcms2::ToneCurve::new(g)
}

fn rgb(primaries: &lcms2::CIExyYTRIPLE, curves: [&lcms2::ToneCurve; 3]) -> lcms2::Profile {
    lcms2::Profile::new_rgb(&d65(), primaries, &curves).unwrap()
}

/// The linear working profile (`cms::linear_working`'s construction).
fn working_profile(grey: bool) -> lcms2::Profile {
    if grey {
        lcms2::Profile::new_gray(&d65(), &gamma(1.0)).unwrap()
    } else {
        let g = gamma(1.0);
        rgb(&pixlrgb_primaries(), [&g, &g, &g])
    }
}

/// The profile `cms::profile_for` builds for a built-in space.
fn dest_profile(space: &ColorSpaceRef) -> lcms2::Profile {
    let one = |p: lcms2::CIExyYTRIPLE, curve: lcms2::ToneCurve| rgb(&p, [&curve, &curve, &curve]);
    match space {
        ColorSpaceRef::Srgb => lcms2::Profile::new_srgb(),
        ColorSpaceRef::LinearSrgb => one(srgb_primaries(), gamma(1.0)),
        ColorSpaceRef::DisplayP3 => one(p3(), srgb_curve()),
        ColorSpaceRef::LinearDisplayP3 => one(p3(), gamma(1.0)),
        ColorSpaceRef::AdobeRgb => one(
            lcms2::CIExyYTRIPLE {
                Red: xy(0.640, 0.330),
                Green: xy(0.210, 0.710),
                Blue: xy(0.150, 0.060),
            },
            gamma(563.0 / 256.0),
        ),
        ColorSpaceRef::Rec709 => one(srgb_primaries(), gamma(2.4)),
        ColorSpaceRef::Rec2020 => one(
            lcms2::CIExyYTRIPLE {
                Red: xy(0.708, 0.292),
                Green: xy(0.170, 0.797),
                Blue: xy(0.131, 0.046),
            },
            gamma(2.4),
        ),
        // `cms::profile_for` parses the published profile
        // (`docs/pixlrgb/PixlRGB.icc`, byte-identical to what PIXL
        // writes), so the destination's colorants are the ICC's s15.16
        // values, not a fresh profile's in-memory doubles.
        ColorSpaceRef::PixlRgb => lcms2::Profile::new_icc(
            &std::fs::read(
                PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("docs/pixlrgb/PixlRGB.icc"),
            )
            .unwrap(),
        )
        .unwrap(),
        ColorSpaceRef::LinearPixlRgb => one(pixlrgb_primaries(), gamma(1.0)),
        ColorSpaceRef::GenericGray22 => lcms2::Profile::new_gray(&d65(), &gamma(2.2)).unwrap(),
        ColorSpaceRef::Rec2100Pq
        | ColorSpaceRef::Rec2100Hlg
        | ColorSpaceRef::Icc(_)
        | ColorSpaceRef::AcesCct
        | ColorSpaceRef::DavinciIntermediate
        | ColorSpaceRef::PixlLog => panic!("no built-in destination profile for {space:?}"),
    }
}

/// A profile written in-test: its name, its bytes, its channels, and
/// whether the analytic ingest rule would take it.
struct Written {
    name: &'static str,
    icc: Vec<u8>,
    channels: u8,
    analytic: bool,
}

fn written() -> Vec<Written> {
    let pixl = |space: ColorSpaceRef| dest_profile(&space).icc().unwrap();
    let srgb = srgb_curve();
    let sampled = lcms2::ToneCurve::new_tabulated(
        &(0..1024)
            .map(|i| (srgb.eval(i as f32 / 1023.0) * 65535.0).round() as u16)
            .collect::<Vec<_>>(),
    );
    let itu = lcms2::ToneCurve::new_parametric(
        4,
        &[1.0 / 0.45, 1.0 / 1.099, 0.099 / 1.099, 1.0 / 4.5, 0.081],
    )
    .unwrap();
    let lifted =
        lcms2::ToneCurve::new_parametric(3, &[1.0 / 0.45, 1.0 / 1.099, 0.099 / 1.099, 1.0 / 4.5])
            .unwrap();
    let rec2020 = lcms2::CIExyYTRIPLE {
        Red: xy(0.708, 0.292),
        Green: xy(0.170, 0.797),
        Blue: xy(0.131, 0.046),
    };
    let adobe = lcms2::CIExyYTRIPLE {
        Red: xy(0.640, 0.330),
        Green: xy(0.210, 0.710),
        Blue: xy(0.150, 0.060),
    };
    let (g18, g22, g563) = (gamma(1.8), gamma(2.2), gamma(563.0 / 256.0));
    let mut a2b0 = rgb(&p3(), [&srgb, &srgb, &srgb]);
    let empty = lcms2::Pipeline::new(3, 3).unwrap();
    assert!(
        a2b0.write_tag(lcms2::TagSignature::AToB0Tag, lcms2::Tag::Pipeline(&empty)),
        "writing the A2B0 tag"
    );
    let mut lab_pcs = rgb(&p3(), [&srgb, &srgb, &srgb]);
    lab_pcs.set_pcs(lcms2::ColorSpaceSignature::LabData);
    let lab =
        lcms2::Profile::new_lab4_context(lcms2::GlobalContext::new(), &xy(0.3457, 0.3585)).unwrap();
    let w = |name, p: lcms2::Profile, channels, analytic| Written {
        name,
        icc: p.icc().unwrap(),
        channels,
        analytic,
    };
    vec![
        Written {
            name: "PIXL's sRGB",
            icc: pixl(ColorSpaceRef::Srgb),
            channels: 3,
            analytic: true,
        },
        Written {
            name: "PIXL's Display P3",
            icc: pixl(ColorSpaceRef::DisplayP3),
            channels: 3,
            analytic: true,
        },
        Written {
            name: "PIXL's Adobe RGB",
            icc: pixl(ColorSpaceRef::AdobeRgb),
            channels: 3,
            analytic: true,
        },
        Written {
            name: "PIXL's Rec.2020",
            icc: pixl(ColorSpaceRef::Rec2020),
            channels: 3,
            analytic: true,
        },
        Written {
            name: "PIXL's linear sRGB",
            icc: pixl(ColorSpaceRef::LinearSrgb),
            channels: 3,
            analytic: true,
        },
        w(
            "Adobe RGB, gamma 563/256",
            rgb(&adobe, [&g563, &g563, &g563]),
            3,
            true,
        ),
        w(
            "Rec.2020, the ITU curve",
            rgb(&rec2020, [&itu, &itu, &itu]),
            3,
            true,
        ),
        w(
            "Rec.2020, a lifted black (near miss: black-point compensation)",
            rgb(&rec2020, [&lifted, &lifted, &lifted]),
            3,
            false,
        ),
        w(
            "sRGB, a sampled 1024-entry curve",
            rgb(&srgb_primaries(), [&sampled, &sampled, &sampled]),
            3,
            true,
        ),
        w(
            "P3, a different curve per channel",
            rgb(&p3(), [&g18, &srgb, &g22]),
            3,
            true,
        ),
        w(
            "grey, gamma 2.2",
            lcms2::Profile::new_gray(&d65(), &g22).unwrap(),
            1,
            true,
        ),
        w("P3 with an A2B0 pipeline (near miss)", a2b0, 3, false),
        w(
            "P3 with a Lab connection space (near miss)",
            lab_pcs,
            3,
            false,
        ),
        w("a Lab profile (near miss)", lab, 3, false),
    ]
}

/// In-test samples: a spread of codes on each channel and a scatter.
fn samples_pixels(channels: u8, depth: Depth, pixels: usize) -> Vec<u8> {
    let max: u32 = if depth == Depth::Eight { 255 } else { 65535 };
    let mut z = 0x0005_DEEC_E66D_u64;
    let mut v = Vec::new();
    for _ in 0..pixels * channels as usize {
        z = z
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        v.push(((z >> 33) as u32) % (max + 1));
    }
    match depth {
        Depth::Eight => v.iter().map(|&c| c as u8).collect(),
        _ => v.iter().flat_map(|&c| (c as u16).to_ne_bytes()).collect(),
    }
}

fn samples(channels: u8, depth: Depth) -> Vec<u8> {
    samples_pixels(channels, depth, 200_000)
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|f| f.to_bits()).collect()
}

fn chunk_bytes(kind: &[u8; 4], data: &[u8]) -> Vec<u8> {
    let mut c = Vec::with_capacity(12 + data.len());
    c.extend_from_slice(&(data.len() as u32).to_be_bytes());
    c.extend_from_slice(kind);
    c.extend_from_slice(data);
    let mut crc = flate2::Crc::new();
    crc.update(kind);
    crc.update(data);
    c.extend_from_slice(&crc.sum().to_be_bytes());
    c
}

/// A PNG of `src` (native-endian codes), grey or RGB, at `depth`, carrying
/// `icc` as its iCCP chunk.
fn png_with_icc(
    width: u32,
    height: u32,
    channels: u8,
    depth: Depth,
    src: &[u8],
    icc: &[u8],
) -> Vec<u8> {
    let mut info = png::Info::default();
    info.width = width;
    info.height = height;
    info.color_type = match channels {
        1 => png::ColorType::Grayscale,
        3 => png::ColorType::Rgb,
        n => panic!("png channels {n}"),
    };
    info.bit_depth = match depth {
        Depth::Eight => png::BitDepth::Eight,
        Depth::Sixteen => png::BitDepth::Sixteen,
        Depth::F32 => panic!("f32 png"),
    };
    let mut out = Vec::new();
    let encoder = png::Encoder::with_info(&mut out, info).unwrap();
    let mut writer = encoder.write_header().unwrap();
    if depth == Depth::Sixteen {
        let mut be = src.to_vec();
        for pair in be.as_chunks_mut::<2>().0 {
            pair.swap(0, 1);
        }
        writer.write_image_data(&be).unwrap();
    } else {
        writer.write_image_data(src).unwrap();
    }
    writer.finish().unwrap();
    let mut iccp = b"test\0".to_vec();
    iccp.push(0); // compression method: deflate
    let mut z = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
    z.write_all(icc).unwrap();
    iccp.extend_from_slice(&z.finish().unwrap());
    let mut tagged = out[..33].to_vec();
    tagged.extend_from_slice(&chunk_bytes(b"iCCP", &iccp));
    tagged.extend_from_slice(&out[33..]);
    tagged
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

fn decode_graph(
    source: FileSource,
    input: InputFormat,
    colour: SourceColour,
    gain_map: Option<SourceGainMap>,
    threads: u32,
) -> Result<Arc<pixl_engine::graph::ImageValue>, PixlError> {
    let uid = Uid(1);
    let report = render(RenderRequest {
        graph: Graph {
            nodes: vec![Node {
                uid,
                name: "source".into(),
                kind: NodeKind::DecodeFile(DecodeFile {
                    source,
                    input,
                    colour,
                    gain_map,
                    scale: DecodeScale::Full,
                }),
                curves: Vec::new(),
                inputs: Vec::new(),
            }],
            outputs: vec![Output {
                name: "image".into(),
                from: uid,
            }],
        },
        outputs: vec!["image".into()],
        at: Time::ZERO,
        span: RenderSpan::Instant,
        roi: None,
        scale: Rational { num: 1, den: 1 },
        placement: Placement::Cpu,
        threads: pixl_engine::Threads::Scoped(threads),
        limits: None,
        cancel: None,
        cache: None,
        resources: empty_resources(),
    })?;
    match &report.outputs[0].1 {
        Value::Image(img) => Ok(img.clone()),
        other => panic!("expected image, got {other:?}"),
    }
}

fn decode_png_embedded(png: &[u8], threads: u32) -> Result<Vec<f32>, PixlError> {
    let mut resources = empty_resources();
    resources.files.insert("src".into(), Arc::new(png.to_vec()));
    let src = Uid(1);
    let report = render(RenderRequest {
        graph: Graph {
            nodes: vec![Node {
                uid: src,
                name: "source".into(),
                kind: NodeKind::DecodeFile(DecodeFile {
                    source: FileSource::Key("src".into()),
                    input: InputFormat::Png,
                    colour: SourceColour::Embedded,
                    gain_map: None,
                    scale: DecodeScale::Full,
                }),
                curves: Vec::new(),
                inputs: Vec::new(),
            }],
            outputs: vec![Output {
                name: "image".into(),
                from: src,
            }],
        },
        outputs: vec!["image".into()],
        at: Time::ZERO,
        span: RenderSpan::Instant,
        roi: None,
        scale: Rational { num: 1, den: 1 },
        placement: Placement::Cpu,
        threads: pixl_engine::Threads::Scoped(threads),
        limits: None,
        cancel: None,
        cache: None,
        resources,
    })?;
    match &report.outputs[0].1 {
        Value::Image(img) => Ok(img.rgb.cpu()?.to_vec()),
        other => panic!("expected image, got {other:?}"),
    }
}

fn int_format(channels: u8, depth: Depth) -> lcms2::PixelFormat {
    match (channels, depth) {
        (1, Depth::Eight) => lcms2::PixelFormat::GRAY_8,
        (1, Depth::Sixteen) => lcms2::PixelFormat::GRAY_16,
        (3, Depth::Eight) => lcms2::PixelFormat::RGB_8,
        (3, Depth::Sixteen) => lcms2::PixelFormat::RGB_16,
        _ => panic!("int format {channels} at {depth:?}"),
    }
}

fn float_format(channels: u8) -> lcms2::PixelFormat {
    match channels {
        1 => lcms2::PixelFormat::GRAY_FLT,
        3 => lcms2::PixelFormat::RGB_FLT,
        _ => panic!("float format {channels}"),
    }
}

fn intent_of(intent: RenderingIntent) -> lcms2::Intent {
    match intent {
        RenderingIntent::Perceptual => lcms2::Intent::Perceptual,
        RenderingIntent::RelativeColorimetric => lcms2::Intent::RelativeColorimetric,
        RenderingIntent::Saturation => lcms2::Intent::Saturation,
        RenderingIntent::AbsoluteColorimetric => lcms2::Intent::AbsoluteColorimetric,
    }
}

fn transform_bits(
    src: &[u8],
    channels: u8,
    depth: Depth,
    from: &lcms2::Profile,
    to: &lcms2::Profile,
    intent: lcms2::Intent,
    bpc: bool,
) -> Result<Vec<f32>, lcms2::Error> {
    let flags = if bpc {
        lcms2::Flags::NO_CACHE | lcms2::Flags::BLACKPOINT_COMPENSATION
    } else {
        lcms2::Flags::NO_CACHE | lcms2::Flags::<lcms2::AllowCache>::default()
    };
    let t =
        lcms2::Transform::<u8, u8, lcms2::GlobalContext, lcms2::DisallowCache>::new_flags_context(
            lcms2::GlobalContext::new(),
            from,
            int_format(channels, depth),
            to,
            float_format(channels),
            intent,
            flags,
        )?;
    let pixels = src.len() / (channels as usize * depth_bytes(depth));
    let mut out = vec![0f32; pixels * channels as usize];
    let dst = bytemuck::cast_slice_mut::<f32, u8>(&mut out);
    t.transform_pixels(src, dst);
    Ok(out)
}

/// The guarded ingest against Little CMS's, bit for bit, on `src`.
fn same_as_little_cms(
    icc: &[u8],
    src: &[u8],
    width: u32,
    height: u32,
    channels: u8,
    depth: Depth,
) -> bool {
    let png = png_with_icc(width, height, channels, depth, src, icc);
    let got = decode_png_embedded(&png, 8).expect("embedded decode");
    let from = lcms2::Profile::new_icc(icc).unwrap();
    let to = working_profile(channels == 1);
    let want = transform_bits(
        src,
        channels,
        depth,
        &from,
        &to,
        lcms2::Intent::RelativeColorimetric,
        true,
    )
    .unwrap();
    bits(&got) == bits(&want)
}

#[test]
fn written_profiles_give_little_cms_floats() {
    for p in written() {
        for depth in [Depth::Eight, Depth::Sixteen] {
            let analytic = eligible(&p.icc, p.channels);
            println!(
                "{} at {depth:?}: expected analytic {}, lcms tags say {analytic}",
                p.name, p.analytic
            );
            let src = samples(p.channels, depth);
            let width = 500;
            let height =
                (src.len() / (p.channels as usize * depth_bytes(depth)) / width as usize) as u32;
            let png = png_with_icc(width, height, p.channels, depth, &src, &p.icc);
            let got = decode_png_embedded(&png, 8);
            let from = lcms2::Profile::new_icc(&p.icc).unwrap();
            let to = working_profile(p.channels == 1);
            let want = transform_bits(
                &src,
                p.channels,
                depth,
                &from,
                &to,
                lcms2::Intent::RelativeColorimetric,
                true,
            );
            match (got, want) {
                (Ok(g), Ok(w)) => {
                    assert!(bits(&g) == bits(&w), "{} at {depth:?}: the floats", p.name)
                }
                (Err(_), Err(_)) => {}
                (g, w) => panic!(
                    "{} at {depth:?}: {} against {}",
                    p.name,
                    g.is_ok(),
                    w.is_ok()
                ),
            }
        }
    }
}

#[test]
fn the_a2b0_near_miss_is_read_through_its_pipeline() {
    let with = {
        let mut p = rgb(&p3(), [&srgb_curve(), &srgb_curve(), &srgb_curve()]);
        let empty = lcms2::Pipeline::new(3, 3).unwrap();
        assert!(p.write_tag(lcms2::TagSignature::AToB0Tag, lcms2::Tag::Pipeline(&empty)));
        p.icc().unwrap()
    };
    let without = rgb(&p3(), [&srgb_curve(), &srgb_curve(), &srgb_curve()])
        .icc()
        .unwrap();
    let width = 500;
    let height = 400;
    let src = samples(3, Depth::Sixteen);
    let lin = |icc: &[u8]| {
        let png = png_with_icc(width, height, 3, Depth::Sixteen, &src, icc);
        let img = decode_png_embedded(&png, 8).unwrap();
        bits(&img)
    };
    assert!(lin(&with) != lin(&without));
}

#[test]
fn the_ingest_is_the_same_at_any_thread_count() {
    let icc = dest_profile(&ColorSpaceRef::DisplayP3).icc().unwrap();
    for depth in [Depth::Eight, Depth::Sixteen] {
        let src = samples(3, depth);
        let width = 500;
        let height = 400;
        let png = png_with_icc(width, height, 3, depth, &src, &icc);
        let one = decode_png_embedded(&png, 1).unwrap();
        let many = decode_png_embedded(&png, 8).unwrap();
        assert!(bits(&one) == bits(&many), "{depth:?}");
    }
}

/// The picture files of one fixture directory.
fn pictures(dir: &str) -> Vec<PathBuf> {
    let mut files: Vec<PathBuf> =
        std::fs::read_dir(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(dir))
            .unwrap()
            .map(|e| e.unwrap().path())
            .filter(|p| {
                p.extension().is_some_and(|e| {
                    ["jpg", "jpeg", "png", "heic", "jxl", "tif", "tiff", "webp"]
                        .contains(&e.to_string_lossy().to_lowercase().as_str())
                })
            })
            .collect();
    files.sort();
    files
}

fn probe_path(path: &Path) -> Result<SourceInfo, PixlError> {
    probe(Source::Path(path.to_string_lossy().into_owned()))
}

/// A file's metadata through `SourceMetadata`.
fn meta_of_path(path: &str, input: InputFormat) -> Result<Meta, PixlError> {
    let uid = Uid(1);
    let report = render(RenderRequest {
        graph: Graph {
            nodes: vec![Node {
                uid,
                name: "meta".into(),
                kind: NodeKind::SourceMetadata(SourceMetadata {
                    source: FileSource::Path(path.to_string()),
                    input,
                }),
                curves: Vec::new(),
                inputs: Vec::new(),
            }],
            outputs: vec![Output {
                name: "meta".into(),
                from: uid,
            }],
        },
        outputs: vec!["meta".into()],
        at: Time::ZERO,
        span: RenderSpan::Instant,
        roi: None,
        scale: Rational { num: 1, den: 1 },
        placement: Placement::Cpu,
        threads: pixl_engine::Threads::Scoped(1),
        limits: None,
        cancel: None,
        cache: None,
        resources: empty_resources(),
    })?;
    match &report.outputs[0].1 {
        Value::Measurement(m) => Ok((**m).downcast_ref::<Meta>().unwrap().clone()),
        other => panic!("expected Meta, got {other:?}"),
    }
}

/// A file's own samples, left as they are, with the profile they are in:
/// `None` when the file states its colour some other way.
#[allow(clippy::type_complexity)]
fn own_samples(path: &Path, sample: PixelSample) -> Option<(Vec<u8>, u32, u32, u8, Vec<u8>)> {
    let path_str = path.to_string_lossy().into_owned();
    let info = probe_path(path).ok()?;
    if info.transfer.is_hdr() || !info.has_icc {
        return None;
    }
    let channels = if info.channels <= 2 { 1 } else { 3 };
    let depth = if sample == PixelSample::U8 {
        Depth::Eight
    } else {
        Depth::Sixteen
    };
    let gain_map = info.gain_map.as_ref().map(|_| SourceGainMap::Base);
    let img = decode_graph(
        FileSource::Path(path_str.clone()),
        info.input,
        SourceColour::Stated {
            space: ColorSpaceRef::LinearPixlRgb,
        },
        gain_map,
        8,
    )
    .ok()?;
    let f = img.rgb.cpu().ok()?;
    let icc = meta_of_path(&path_str, info.input).ok()?.icc?;
    // A profile that does not describe the pixels' colour model is refused by
    // the decoders; old `own_samples` skipped it too.
    let p = lcms2::Profile::new_icc(&icc).ok()?;
    let fits = match channels {
        1 => p.color_space() == lcms2::ColorSpaceSignature::GrayData,
        _ => p.color_space() == lcms2::ColorSpaceSignature::RgbData,
    };
    if !fits {
        return None;
    }
    let (w, h) = (img.rect.width, img.rect.height);
    let max = if depth == Depth::Eight {
        255.0
    } else {
        65535.0
    };
    let src: Vec<u8> = match depth {
        Depth::Eight => f
            .iter()
            .map(|&v| (v.clamp(0.0, 1.0) * max).round() as u8)
            .collect(),
        _ => f
            .iter()
            .flat_map(|&v| ((v.clamp(0.0, 1.0) * max).round() as u16).to_ne_bytes())
            .collect(),
    };
    Some((src, w, h, channels, icc))
}

/// What the eligibility rule says of `icc`, read independently with lcms2.
fn eligible(icc: &[u8], channels: u8) -> bool {
    let Ok(p) = lcms2::Profile::new_icc(icc) else {
        return false;
    };
    let lut = [
        lcms2::TagSignature::AToB0Tag,
        lcms2::TagSignature::AToB1Tag,
        lcms2::TagSignature::AToB2Tag,
        lcms2::TagSignature::DToB0Tag,
        lcms2::TagSignature::DToB1Tag,
        lcms2::TagSignature::DToB2Tag,
        lcms2::TagSignature::DToB3Tag,
    ]
    .iter()
    .any(|&t| p.has_tag(t));
    let xyz = p.pcs() == lcms2::ColorSpaceSignature::XYZData;
    match channels {
        3 => {
            p.color_space() == lcms2::ColorSpaceSignature::RgbData
                && p.is_matrix_shaper()
                && xyz
                && !lut
        }
        _ => p.color_space() == lcms2::ColorSpaceSignature::GrayData && xyz && !lut,
    }
}

/// Every fixture with an embedded profile: the graph's output floats are
/// Little CMS's on the file's own samples, at 8 and 16 bits.
#[test]
fn the_corpus_gives_little_cms_floats() {
    little_cms_floats(pictures("tests/images"));
}

/// The same on the iPhone files' Display P3 profiles.
#[test]
#[ignore = "needs a private iPhone corpus; see tests/heic/README.md"]
fn the_iphone_corpus_gives_little_cms_floats() {
    little_cms_floats(pictures("tests/heic"));
}

fn little_cms_floats(files: Vec<PathBuf>) {
    let mut seen = 0;
    for path in files {
        for sample in [PixelSample::U8, PixelSample::U16] {
            let Some((src, width, height, channels, icc)) = own_samples(&path, sample) else {
                continue;
            };
            let channels = if channels >= 3 { 3 } else { 1 };
            let depth = if sample == PixelSample::U8 {
                Depth::Eight
            } else {
                Depth::Sixteen
            };
            seen += 1;
            let analytic = eligible(&icc, channels);
            let name = path.file_name().unwrap().to_string_lossy();
            println!(
                "{name} at {depth:?}: eligible {}, analytic {analytic}",
                eligible(&icc, channels)
            );
            assert!(
                same_as_little_cms(&icc, &src, width, height, channels, depth),
                "{name} at {depth:?}: the floats"
            );
        }
    }
    assert!(seen > 0, "no file in the corpus carries a profile");
}

// ── Pass 110: the no-grade conversion into F32 ─────────────────────────────

/// Pass 110's bar, set before data (2026-10-07): F32 max
/// relative |Δ| and max ΔE2000 against Little CMS's direct transform.
const MAX_RELATIVE: f64 = 1e-6;
const MAX_DE2000: f64 = 0.01;

const DESTINATIONS: [ColorSpaceRef; 7] = [
    ColorSpaceRef::Srgb,
    ColorSpaceRef::DisplayP3,
    ColorSpaceRef::AdobeRgb,
    ColorSpaceRef::Rec2020,
    ColorSpaceRef::LinearSrgb,
    ColorSpaceRef::LinearDisplayP3,
    ColorSpaceRef::PixlRgb,
];

const INTENTS: [RenderingIntent; 4] = [
    RenderingIntent::RelativeColorimetric,
    RenderingIntent::Perceptual,
    RenderingIntent::Saturation,
    RenderingIntent::AbsoluteColorimetric,
];

/// `a` (the analytic move's floats) against `b` (Little CMS's), both
/// encoded in `to`: max relative |Δ| over every sample and max ΔE2000 over
/// every pixel, read through Little CMS into Lab (D50).
fn apart(a: &[f32], b: &[f32], to: &lcms2::Profile) -> (f64, f64) {
    let mut rel = 0.0f64;
    let mut differing = Vec::new();
    for (i, (pa, pb)) in a
        .as_chunks::<3>()
        .0
        .iter()
        .zip(b.as_chunks::<3>().0)
        .enumerate()
    {
        let mut d = false;
        for (&x, &y) in pa.iter().zip(pb) {
            if x.to_bits() != y.to_bits() {
                d = true;
                let r =
                    (x as f64 - y as f64).abs() / (y as f64).abs().max(f32::MIN_POSITIVE as f64);
                rel = rel.max(r);
            }
        }
        if d {
            differing.push(i);
        }
    }
    if differing.is_empty() {
        return (0.0, 0.0);
    }
    let lab =
        lcms2::Profile::new_lab4_context(lcms2::GlobalContext::new(), &xy(0.3457, 0.3585)).unwrap();
    let t: lcms2::Transform<[f32; 3], [f64; 3]> = lcms2::Transform::new(
        to,
        lcms2::PixelFormat::RGB_FLT,
        &lab,
        lcms2::PixelFormat::Lab_DBL,
        lcms2::Intent::RelativeColorimetric,
    )
    .unwrap();
    let pick = |v: &[f32]| -> Vec<[f32; 3]> {
        differing
            .iter()
            .map(|&i| [v[3 * i], v[3 * i + 1], v[3 * i + 2]])
            .collect()
    };
    let (pa, pb) = (pick(a), pick(b));
    let mut la = vec![[0f64; 3]; pa.len()];
    let mut lb = vec![[0f64; 3]; pb.len()];
    t.transform_pixels(&pa, &mut la);
    t.transform_pixels(&pb, &mut lb);
    let de = la
        .iter()
        .zip(&lb)
        .map(|(x, y)| colorfit::lab::delta_e_2000(*x, *y))
        .fold(0.0, f64::max);
    (rel, de)
}

fn floats(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect()
}

fn base_request(source: Source, input: InputFormat) -> ConvertRequest {
    ConvertRequest {
        source,
        sink: Sink::Bytes,
        input,
        resize: Resize::None,
        resampler: Resampler::Lanczos3,
        pixel: PixelSpec {
            depth: Some(Depth::F32),
            channels: Some(3),
        },
        encode: Encode::Pixels {
            sample: PixelSample::F32,
        },
        metadata: MetadataPolicy {
            icc: true,
            ..MetadataPolicy::strip_all()
        },
        color: ColorPolicy::Preserve,
        raw: None,
        upscaler: None,
        grade: None,
        dither: Dither::None,
        hdr: None,
        sdr: None,
        gain_map: None,
        threads: 8,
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
        cancel: None,
        sessions: Vec::new(),
        decode_reduce: None,
    }
}

fn depth_bytes(depth: Depth) -> usize {
    match depth {
        Depth::Eight => 1,
        Depth::Sixteen => 2,
        Depth::F32 => 4,
    }
}

fn graph_written(report: ConvertGraphReport) -> Vec<u8> {
    match report.written {
        GraphWritten::Bytes(bytes) => bytes,
        GraphWritten::File { path, .. } => panic!("expected Sink::Bytes, wrote {path}"),
    }
}

fn graph_to_f32(
    png: &[u8],
    to: &ColorSpaceRef,
    intent: RenderingIntent,
    bpc: bool,
) -> Result<Vec<f32>, PixlError> {
    let mut req = base_request(Source::Bytes(png.to_vec()), InputFormat::Png);
    req.color = ColorPolicy::ConvertTo {
        to: to.clone(),
        intent,
        black_point_compensation: bpc,
        gamut: pixl_engine::ConvertGamut::Clip,
    };
    Ok(floats(&graph_written(convert(req)?)))
}

/// A compact mixed sample set for the bar test (512 pixels), deterministic.
fn bar_samples(depth: Depth, pixels: usize) -> Vec<u8> {
    samples_pixels(3, depth, pixels)
}

fn source_png(depth: Depth, src: &[u8], icc: &[u8]) -> (Vec<u8>, u32, u32) {
    let pixels = src.len() / (3 * depth_bytes(depth));
    let width = pixels.min(512) as u32;
    let height = pixels.div_ceil(width.max(1) as usize) as u32;
    let need = width as usize * height as usize * 3 * depth_bytes(depth);
    let mut padded = src.to_vec();
    padded.resize(need, 0);
    let png = png_with_icc(width, height, 3, depth, &padded, icc);
    (png, width, height)
}

/// Every RGB source (the written profiles and the corpus files with one) at
/// 8 and 16 bits, into every built-in destination, at every intent with and
/// without black-point compensation: the no-grade F32 conversion's floats
/// against Little CMS's direct transform, held to the bar.
#[test]
fn the_no_grade_f32_move_is_inside_the_bar() {
    let mut sources: Vec<(String, Vec<u8>, Depth, Vec<u8>)> = Vec::new();
    for p in written().into_iter().filter(|p| p.channels == 3) {
        if !p.analytic {
            continue;
        }
        for depth in [Depth::Eight, Depth::Sixteen] {
            let src = bar_samples(depth, 512);
            sources.push((p.name.to_string(), p.icc.clone(), depth, src));
        }
    }
    let srgb = dest_profile(&ColorSpaceRef::Srgb).icc().unwrap();
    sources.push((
        "untagged (sRGB)".into(),
        srgb,
        Depth::Sixteen,
        bar_samples(Depth::Sixteen, 512),
    ));
    for path in pictures("tests/images") {
        for (sample, depth) in [
            (PixelSample::U8, Depth::Eight),
            (PixelSample::U16, Depth::Sixteen),
        ] {
            if let Some((mut src, _, _, 3, icc)) = own_samples(&path, sample) {
                if !eligible(&icc, 3) {
                    continue;
                }
                // The first 512 pixels keep the case count bounded.
                let need = 512 * 3 * depth_bytes(depth);
                src.truncate(src.len().min(need));
                if src.is_empty() {
                    continue;
                }
                let name = path.file_name().unwrap().to_string_lossy().into_owned();
                sources.push((name, icc, depth, src));
            }
        }
    }
    let mut checked = 0;
    for (name, icc, depth, src) in &sources {
        let (png, _, _) = source_png(*depth, src, icc);
        let from = lcms2::Profile::new_icc(icc).unwrap();
        for to_space in &DESTINATIONS {
            let to = dest_profile(to_space);
            for intent in INTENTS {
                for bpc in [false, true] {
                    let label = format!(
                        "{name} {depth:?} → {} {intent:?} bpc {bpc}",
                        to_space.name()
                    );
                    let got = graph_to_f32(&png, to_space, intent, bpc).unwrap();
                    let want =
                        transform_bits(src, 3, *depth, &from, &to, intent_of(intent), bpc).unwrap();
                    let (rel, de) = apart(&got, &want, &to);
                    if rel > 0.0 {
                        println!("{label}: max relative {rel:.3e}, max ΔE2000 {de:.5}");
                    }
                    assert!(
                        rel <= MAX_RELATIVE && de <= MAX_DE2000,
                        "{label}: max relative {rel:.3e}, max ΔE2000 {de:.5}"
                    );
                    checked += 1;
                }
            }
        }
    }
    println!("Pass 110: {checked} cases inside the bar");
    assert!(checked > 0);
}

/// End to end: a no-grade `ConvertTo` into F32 pixels equals Little CMS's
/// direct transform of the decoded samples, bit for bit, on the corpus.
#[test]
fn a_no_grade_f32_convert_is_little_cms_floats() {
    let mut checked = 0;
    for path in pictures("tests/images") {
        let Some((src, _, _, 3, icc)) = own_samples(&path, PixelSample::U16) else {
            continue;
        };
        let path_str = path.to_string_lossy().into_owned();
        let info = probe(Source::Path(path_str.clone())).unwrap();
        if info.depth != Depth::Sixteen {
            continue;
        }
        let to = ColorSpaceRef::DisplayP3;
        let mut req = base_request(Source::Path(path_str.clone()), info.input);
        req.color = ColorPolicy::ConvertTo {
            to: to.clone(),
            intent: RenderingIntent::RelativeColorimetric,
            black_point_compensation: false,
            gamut: pixl_engine::ConvertGamut::Clip,
        };
        req.gain_map = info.gain_map.map(|_| GainMapMode::Base);
        let report = convert(req).unwrap();
        let got = floats(&graph_written(report));
        let from = lcms2::Profile::new_icc(&icc).unwrap();
        // A no-grade convert is Pass 110's direct move: the decoded
        // integers in one transform to the destination, at the caller's
        // intent and black-point setting — not staged through the
        // linear working space (whose ingest always compensates black,
        // at a different setting than the caller stated here).
        let want = transform_bits(
            &src,
            3,
            Depth::Sixteen,
            &from,
            &dest_profile(&to),
            lcms2::Intent::RelativeColorimetric,
            false,
        )
        .unwrap();
        assert!(
            bits(&got) == bits(&want),
            "{}",
            path.file_name().unwrap().to_string_lossy()
        );
        checked += 1;
    }
    assert!(
        checked > 0,
        "no 16-bit file in the corpus carries a profile"
    );
}
