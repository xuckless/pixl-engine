//! `RasterRef` in every format it takes (Playroom's E33 and E47(b)): the
//! same plane as a PNG, an uncompressed or compressed TIFF and a lossless
//! JPEG XL, on disk or in memory, renders the same bytes through every
//! reader — a raster mask, a depth range's map, an overlay and a lens
//! flat-field. What the readers refuse is refused by the variant's field.
//!
//! Every picture is synthetic, made here, so nothing is fetched.

use pixl_engine::graph::lower::convert::{ConvertGraphReport, Written};
use pixl_engine::graph::nodes::pipeline::FileSource;
use pixl_engine::graph::nodes::pipeline::encode_file::{
    EncodeFile, LinearSpace, OutputSignal, SdrSignal, SdrSpace,
};
use pixl_engine::graph::nodes::pipeline::source_metadata::SourceMetadata;
use pixl_engine::graph::nodes::pixel_source::{
    CallerPixels, PixelAlpha, PixelColour, PixelSamples, PixelSource, SignalRange,
};
use pixl_engine::graph::{
    Graph, Input, Node, NodeKind, Output, Placement, RenderRequest, RenderSpan, Resources, Uid,
    Value, render,
};
use pixl_engine::*;
use std::collections::HashMap;
use std::sync::Arc;

const W: u32 = 96;
const H: u32 = 64;

fn scratch(name: &str) -> String {
    let dir = std::env::temp_dir().join("pixl-engine-tests");
    std::fs::create_dir_all(&dir).expect("could not create the scratch directory");
    dir.join(name).to_string_lossy().into_owned()
}

fn png_encode() -> Encode {
    Encode::Png {
        compression: PngCompression::Fast,
        filter: PngFilter::NoFilter,
    }
}

fn jxl_lossless() -> Encode {
    Encode::JxlLossless {
        effort: 3,
        threads: 1,
    }
}

fn tiff(compression: TiffCompression) -> Encode {
    Encode::Tiff { compression }
}

/// An image whose sample `c` at `(x, y)` is `f(x, y, c)` in `0..=1`, at
/// `depth` (8 or 16 bits), untagged.
fn image(
    width: u32,
    height: u32,
    channels: u8,
    depth: Depth,
    f: impl Fn(u32, u32, u8) -> f64,
) -> Image {
    let mut data = Vec::new();
    for y in 0..height {
        for x in 0..width {
            for c in 0..channels {
                let v = f(x, y, c).clamp(0.0, 1.0);
                match depth {
                    Depth::Eight => data.push((v * 255.0).round() as u8),
                    _ => data.extend_from_slice(&((v * 65535.0).round() as u16).to_ne_bytes()),
                }
            }
        }
    }
    Image {
        width,
        height,
        channels,
        depth,
        data,
        meta: Meta::default(),
    }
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

fn pixels_of(img: &Image) -> PixelSamples {
    match img.depth {
        Depth::Eight => PixelSamples::U8(img.data.clone()),
        Depth::Sixteen => PixelSamples::U16(
            img.data
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| u16::from_ne_bytes([c[0], c[1]]))
                .collect(),
        ),
        Depth::F32 => PixelSamples::F32(
            img.data
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
                .collect(),
        ),
    }
}

/// Write `img` in `encode`'s container from the graph, carrying the working
/// space's linear profile so the file states what its samples are. At
/// 8 bits linear PixlRGB is refused by the depth guard (`EncodeFile`:
/// PixlRGB at 8 bits bands), so — as `tests/pixels_sink.rs`'s `pixl_icc`
/// does — the matched SDR space is stated at both ends instead: sRGB for
/// colour, generic grey 2.2 for a grey plane.
fn encoded(img: &Image, encode: &Encode) -> Vec<u8> {
    let alpha = matches!(img.channels, 2 | 4);
    let (colour, signal) = if img.depth == Depth::Eight {
        let (space, sdr_space) = if img.channels == 1 {
            (ColorSpaceRef::GenericGray22, SdrSpace::GenericGray22)
        } else {
            (ColorSpaceRef::Srgb, SdrSpace::Srgb)
        };
        (
            PixelColour::Space { space },
            OutputSignal::Sdr(SdrSignal {
                space: sdr_space,
                intent: RenderingIntent::RelativeColorimetric,
                black_point_compensation: false,
                gamut: GamutMap::Clip,
            }),
        )
    } else {
        (
            PixelColour::WorkingLinear { peak_nits: 203.0 },
            OutputSignal::Linear {
                space: LinearSpace::PixlRgb,
            },
        )
    };
    let pixel = Uid(1);
    let sink = Uid(2);
    let graph = Graph {
        nodes: vec![
            Node {
                uid: pixel,
                name: "pixel".into(),
                kind: NodeKind::PixelSource(PixelSource {
                    key: "p".into(),
                    colour,
                    range: SignalRange::Full,
                    alpha: if alpha {
                        PixelAlpha::Straight
                    } else {
                        PixelAlpha::None
                    },
                }),
                curves: Vec::new(),
                inputs: Vec::new(),
            },
            Node {
                uid: sink,
                name: "sink".into(),
                kind: NodeKind::EncodeFile(EncodeFile {
                    direct: None,
                    encode: encode.clone(),
                    signal,
                    depth: img.depth,
                    dither: Dither::None,
                    alpha,
                    metadata: MetadataPolicy {
                        exif: false,
                        icc: true,
                        xmp: false,
                        iptc: false,
                    },
                    reset_exif_orientation: false,
                }),
                curves: Vec::new(),
                inputs: vec![Input {
                    port: "image".into(),
                    from: pixel,
                }],
            },
        ],
        outputs: vec![Output {
            name: "file".into(),
            from: sink,
        }],
    };
    let mut resources = empty_resources();
    resources.pixels.insert(
        "p".into(),
        Arc::new(CallerPixels {
            width: img.width,
            height: img.height,
            channels: img.channels,
            samples: pixels_of(img),
        }),
    );
    let report = render(RenderRequest {
        graph,
        outputs: vec!["file".into()],
        at: Time::ZERO,
        span: RenderSpan::Instant,
        roi: None,
        scale: Rational { num: 1, den: 1 },
        placement: Placement::Cpu,
        threads: pixl_engine::Threads::Scoped(1),
        limits: None,
        cancel: None,
        cache: None,
        resources,
    })
    .unwrap_or_else(|e| panic!("could not write the fixture as {encode:?}: {e}"));
    match &report.outputs[0].1 {
        Value::Encoded(bytes) => bytes.as_ref().clone(),
        other => panic!("expected encoded bytes, got {other:?}"),
    }
}

fn written(report: ConvertGraphReport) -> Vec<u8> {
    match report.written {
        Written::Bytes(bytes) => bytes,
        Written::File { path, .. } => panic!("expected Sink::Bytes, wrote {path}"),
    }
}

fn encode_detail(report: &ConvertGraphReport) -> &str {
    report
        .render
        .nodes
        .iter()
        .find(|n| n.kind == "EncodeFile")
        .and_then(|n| n.detail.as_deref())
        .expect("EncodeFile reports its output")
}

fn output_dims(report: &ConvertGraphReport) -> (u32, u32, u8) {
    let sizes = encode_detail(report)
        .split_whitespace()
        .nth(1)
        .expect("dimensions");
    let mut parts = sizes.split('×');
    (
        parts.next().unwrap().parse().unwrap(),
        parts.next().unwrap().parse().unwrap(),
        parts.next().unwrap().parse().unwrap(),
    )
}

fn decode_raw(bytes: &[u8], input: InputFormat, depth: Depth, channels: u8) -> Image {
    // Eight is read at sixteen and scaled back by 257: an 8-bit output
    // described by the assigned PixlRGB is refused by `pixel.depth` (the
    // same rule, for sample sinks as for files), and the lossless
    // fixture's codes come back exact at sixteen (code × 257) and exact
    // again divided by it.
    let read = if depth == Depth::Eight {
        Depth::Sixteen
    } else {
        depth
    };
    let sample = match read {
        Depth::Eight => PixelSample::U8,
        Depth::Sixteen => PixelSample::U16,
        Depth::F32 => PixelSample::F32,
    };
    let mut req = request(bytes.to_vec());
    req.input = input;
    req.color = ColorPolicy::Assign {
        to: ColorSpaceRef::LinearPixlRgb,
    };
    req.pixel = PixelSpec {
        depth: Some(read),
        channels: Some(channels),
    };
    req.encode = Encode::Pixels { sample };
    req.metadata = MetadataPolicy {
        icc: true,
        ..MetadataPolicy::strip_all()
    };
    let report = convert(req).unwrap_or_else(|e| panic!("decode raw {input:?}: {e:?}"));
    let (width, height, ch) = output_dims(&report);
    let raw = written(report);
    let data = match depth {
        Depth::Eight => raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| {
                let v = u32::from(u16::from_le_bytes([c[0], c[1]]));
                ((v + 128) / 257).min(255) as u8
            })
            .collect(),
        Depth::Sixteen => raw
            .as_chunks::<2>()
            .0
            .iter()
            .flat_map(|c| u16::from_le_bytes([c[0], c[1]]).to_ne_bytes())
            .collect(),
        Depth::F32 => raw
            .as_chunks::<4>()
            .0
            .iter()
            .flat_map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]).to_ne_bytes())
            .collect(),
    };
    Image {
        width,
        height,
        channels: ch,
        depth,
        data,
        meta: Meta::default(),
    }
}

fn meta_of(input: InputFormat, bytes: &[u8]) -> Meta {
    let uid = Uid(1);
    let graph = Graph {
        nodes: vec![Node {
            uid,
            name: "meta".into(),
            kind: NodeKind::SourceMetadata(SourceMetadata {
                source: FileSource::Key("src".into()),
                input,
            }),
            curves: Vec::new(),
            inputs: Vec::new(),
        }],
        outputs: vec![Output {
            name: "meta".into(),
            from: uid,
        }],
    };
    let mut resources = empty_resources();
    resources
        .files
        .insert("src".into(), Arc::new(bytes.to_vec()));
    let report = render(RenderRequest {
        graph,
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
        resources,
    })
    .expect("render SourceMetadata");
    match &report.outputs[0].1 {
        Value::Measurement(m) => (**m).downcast_ref::<Meta>().unwrap().clone(),
        other => panic!("expected Meta, got {other:?}"),
    }
}

fn write(name: &str, bytes: &[u8]) -> String {
    let path = scratch(name);
    std::fs::write(&path, bytes).unwrap();
    path
}

/// The same pixels as every `RasterRef` variant: PNG, an uncompressed and an
/// LZW TIFF, a lossless JPEG XL, each as a path and as bytes.
fn every_variant(tag: &str, img: &Image) -> Vec<(String, RasterRef)> {
    let png = encoded(img, &png_encode());
    let tiff_none = encoded(img, &tiff(TiffCompression::None));
    let tiff_lzw = encoded(img, &tiff(TiffCompression::Lzw));
    let jxl = encoded(img, &jxl_lossless());
    // The lossless JPEG XL holds the integers exactly: what the readers get.
    let back = decode_raw(&jxl, InputFormat::Jxl, img.depth, img.channels);
    assert_eq!(
        (back.channels, back.depth, &back.data),
        (img.channels, img.depth, &img.data),
        "{tag}: a lossless JPEG XL holds the plane's samples exactly"
    );
    vec![
        (
            "Png".into(),
            RasterRef::Png(write(&format!("raster_{tag}.png"), &png)),
        ),
        ("PngBytes".into(), RasterRef::PngBytes(png)),
        (
            "Tiff (none)".into(),
            RasterRef::Tiff(write(&format!("raster_{tag}.tif"), &tiff_none)),
        ),
        ("TiffBytes (none)".into(), RasterRef::TiffBytes(tiff_none)),
        ("TiffBytes (lzw)".into(), RasterRef::TiffBytes(tiff_lzw)),
        (
            "Jxl".into(),
            RasterRef::Jxl(write(&format!("raster_{tag}.jxl"), &jxl)),
        ),
        ("JxlBytes".into(), RasterRef::JxlBytes(jxl)),
    ]
}

/// The picture every render starts from: an untagged 8-bit RGB PNG.
fn base() -> Vec<u8> {
    let img = image(W, H, 3, Depth::Eight, |x, y, c| {
        0.1 + 0.8 * ((x as f64 / W as f64) * 0.6 + (y as f64 / H as f64) * 0.3) - 0.05 * c as f64
    });
    encoded(&img, &png_encode())
}

fn request(source: Vec<u8>) -> ConvertRequest {
    ConvertRequest {
        source: Source::Bytes(source),
        sink: Sink::Bytes,
        input: InputFormat::Png,
        resize: Resize::None,
        resampler: Resampler::Lanczos3,
        pixel: PixelSpec::keep(),
        encode: png_encode(),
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
        measure: None,
        sdr: None,
        gain_map: None,
        cancel: None,
        sessions: Vec::new(),
        decode_reduce: None,
    }
}

fn rendered(what: &str, req: ConvertRequest) -> Vec<u8> {
    let report = convert(req).unwrap_or_else(|e| panic!("{what}: {e:?}"));
    written(report)
}

fn refused(req: ConvertRequest) -> (String, String) {
    match convert(req) {
        Err(PixlError::InvalidRequest { field, detail }) => (field, detail),
        other => panic!("expected a refusal by field, got {other:?}"),
    }
}

fn masked(component: MaskShape) -> Grade {
    Grade {
        layers: vec![GradeLayer {
            name: String::new(),
            enabled: true,
            opacity: 1.0,
            mask: Some(Mask {
                components: vec![MaskComponent {
                    shape: component,
                    mode: MaskMode::Add,
                    opacity: 1.0,
                    invert: false,
                    feather: Feather::NONE,
                    refine: None,
                    smooth: 0.0,
                    contrast: 0.0,
                    shift: 0.0,
                }],
                edge: None,
                invert: false,
                space: None,
            }),
            blend: Blend::NORMAL,
            stages: vec![GradeStage {
                space: GradeSpace::LinearWorking,
                ops: vec![GradeOp::Primary({
                    let mut p = Primary::IDENTITY;
                    p.exposure = 1.0;
                    p
                })],
            }],
        }],
    }
}

fn raster_mask(source: RasterRef) -> Grade {
    masked(MaskShape::Raster(RasterMask {
        source,
        resampler: Resampler::Bilinear,
    }))
}

/// Assert every variant renders what the first (the PNG path) renders, and
/// that the render is not the unmasked picture (the plane did something).
fn all_alike(
    tag: &str,
    variants: Vec<(String, RasterRef)>,
    make: impl Fn(RasterRef) -> ConvertRequest,
    untouched: &[u8],
) {
    let mut first: Option<Vec<u8>> = None;
    for (name, source) in variants {
        let out = rendered(&format!("{tag} {name}"), make(source));
        match &first {
            None => {
                assert_ne!(out, untouched, "{tag}: the plane changes the render");
                first = Some(out);
            }
            Some(want) => assert!(
                &out == want,
                "{tag}: {name} renders other bytes than the PNG of the same pixels"
            ),
        }
    }
}

#[test]
fn a_mask_plane_renders_the_same_from_png_tiff_and_lossless_jxl() {
    let base = base();
    let untouched = rendered("ungraded", request(base.clone()));
    // A half-size plane, so the reader's resample runs too; 16 and 8 bits.
    for depth in [Depth::Sixteen, Depth::Eight] {
        let plane = image(W / 2, H / 2, 1, depth, |x, y, _| {
            (x as f64 / (W / 2) as f64) * 0.7 + ((y * 7 + x * 3) % 11) as f64 / 40.0
        });
        let tag = format!("mask{}", if depth == Depth::Eight { 8 } else { 16 });
        all_alike(
            &tag,
            every_variant(&tag, &plane),
            |source| ConvertRequest {
                grade: Some(raster_mask(source)),
                ..request(base.clone())
            },
            &untouched,
        );
    }
}

#[test]
fn a_depth_map_renders_the_same_from_png_tiff_and_lossless_jxl() {
    let base = base();
    let untouched = rendered("ungraded", request(base.clone()));
    let map = image(W, H, 1, Depth::Sixteen, |x, y, _| {
        (x as f64 / W as f64) * 0.8 + (y as f64 / H as f64) * 0.2
    });
    all_alike(
        "depth",
        every_variant("depth", &map),
        |source| ConvertRequest {
            grade: Some(masked(MaskShape::DepthRange(DepthRange {
                depth: DepthSource::Raster(source),
                quantity: DepthQuantity::Depth,
                near: 0.3,
                far: 0.6,
                softness: 0.1,
                resampler: Resampler::Bilinear,
            }))),
            ..request(base.clone())
        },
        &untouched,
    );
}

#[test]
fn a_flat_field_plane_renders_the_same_from_png_tiff_and_lossless_jxl() {
    let base = base();
    let untouched = rendered("ungraded", request(base.clone()));
    let plane = image(W / 4, H / 4, 1, Depth::Sixteen, |x, y, _| {
        let (dx, dy) = (
            x as f64 / (W / 4) as f64 - 0.5,
            y as f64 / (H / 4) as f64 - 0.5,
        );
        1.0 - 0.8 * (dx * dx + dy * dy)
    });
    all_alike(
        "flat",
        every_variant("flat", &plane),
        |plane| ConvertRequest {
            lens: Some(LensCorrection {
                distortion: None,
                lateral_ca: None,
                vignetting: None,
                outside: None,
                resampler: None,
                flat_field: Some(FlatField {
                    plane,
                    resampler: Resampler::Bilinear,
                    apply: VignettingApply::Divide,
                    full_scale: 1.0,
                    amount: 1.0,
                    planes: ChannelPlanes::Frame,
                }),
            }),
            ..request(base.clone())
        },
        &untouched,
    );
}

fn overlay(source: RasterRef) -> Overlay {
    Overlay {
        source,
        rect: OverlayRect {
            x: 0.25,
            y: 0.2,
            width: 0.5,
        },
        opacity: 0.8,
        blend: Blend::NORMAL,
        resampler: Resampler::Lanczos3,
    }
}

/// An overlay with straight alpha, 16-bit RGBA, transparent where its colour
/// is not black (a premultiplying reader would show it).
fn logo() -> Image {
    image(40, 20, 4, Depth::Sixteen, |x, y, c| match c {
        0 => x as f64 / 40.0,
        1 => y as f64 / 20.0,
        2 => 0.7,
        _ => {
            if x < 4 {
                0.0
            } else {
                ((x + y) % 9) as f64 / 8.0
            }
        }
    })
}

#[test]
fn an_overlay_places_the_same_from_png_and_tiff() {
    let base = base();
    let untouched = rendered("no overlay", request(base.clone()));
    // Each file carries the same linear PixlRgb description.
    let variants: Vec<_> = every_variant("overlay", &logo())
        .into_iter()
        .filter(|(n, _)| n.starts_with("Png") || n.starts_with("Tiff"))
        .collect();
    all_alike(
        "overlay",
        variants,
        |source| ConvertRequest {
            overlays: Some(vec![overlay(source)]),
            ..request(base.clone())
        },
        &untouched,
    );
}

/// A JPEG XL states its colour as the file does (an enumerated sRGB when
/// written untagged), so the PNG it is compared with is written with what
/// the JPEG XL reads back as: the same pixels, the same description.
#[test]
fn an_overlay_places_the_same_from_lossless_jxl_as_from_the_same_png() {
    let base = base();
    let untouched = rendered("no overlay", request(base.clone()));
    let img = logo();
    let jxl = encoded(&img, &jxl_lossless());
    let read = decode_raw(&jxl, InputFormat::Jxl, Depth::Sixteen, 4);
    assert_eq!(read.data, img.data, "the samples are exact");
    let png = encoded(&img, &png_encode());
    let png_meta = meta_of(InputFormat::Png, &png);
    let jxl_meta = meta_of(InputFormat::Jxl, &jxl);
    assert_eq!(
        (&png_meta.icc, png_meta.cicp),
        (&jxl_meta.icc, jxl_meta.cicp),
        "the PNG carries the JPEG XL's own description"
    );
    all_alike(
        "overlay-jxl",
        vec![
            ("PngBytes".into(), RasterRef::PngBytes(png)),
            (
                "Jxl".into(),
                RasterRef::Jxl(write("raster_overlay_tagged.jxl", &jxl)),
            ),
            ("JxlBytes".into(), RasterRef::JxlBytes(jxl)),
        ],
        |source| ConvertRequest {
            overlays: Some(vec![overlay(source)]),
            ..request(base.clone())
        },
        &untouched,
    );
}

/// The mask shape node's uid for `grade.layers[0].mask` in `convert`'s
/// namespace, and the field prefixes a refusal carries.
fn mask_source_uid() -> Uid {
    let convert = Uid::derive(Uid(0), "convert");
    let layer = Uid::derive(convert, "grade/layers/0");
    Uid::derive(layer, "mask/c0/shape")
}

fn invalid_mask_field() -> String {
    format!(
        "nodes[{}].mask.components[0].shape.Raster.source",
        mask_source_uid()
    )
}

fn too_large_mask_field() -> &'static str {
    "mask.components[0].shape.Raster.source"
}

#[test]
fn bytes_that_are_not_the_named_format_are_refused_by_the_variant() {
    let plane = image(W / 2, H / 2, 1, Depth::Eight, |x, _, _| x as f64 / 48.0);
    let png = encoded(&plane, &png_encode());
    let jxl = encoded(&plane, &jxl_lossless());
    let tif = encoded(&plane, &tiff(TiffCompression::None));
    for (source, field) in [
        (RasterRef::JxlBytes(png.clone()), "JxlBytes"),
        (RasterRef::TiffBytes(png), "TiffBytes"),
        (RasterRef::PngBytes(jxl.clone()), "PngBytes"),
        (RasterRef::TiffBytes(jxl), "TiffBytes"),
        (RasterRef::PngBytes(tif.clone()), "PngBytes"),
        (RasterRef::JxlBytes(tif), "JxlBytes"),
    ] {
        let (got, detail) = refused(ConvertRequest {
            grade: Some(raster_mask(source)),
            ..request(base())
        });
        assert_eq!(got, format!("{}.{field}", invalid_mask_field()), "{detail}");
        assert!(detail.contains("name the variant"), "{detail}");
    }
}

#[test]
fn a_float_plane_and_a_multi_page_tiff_are_refused_by_the_variant() {
    // A float plane: a raster's codes map onto 0..=1, a float has no full scale.
    let float = Image {
        width: W / 2,
        height: H / 2,
        channels: 1,
        depth: Depth::F32,
        data: (0..(W / 2 * H / 2))
            .flat_map(|i| (i as f32 / 2000.0).to_ne_bytes())
            .collect(),
        meta: Meta::default(),
    };
    for (source, variant) in [
        (
            RasterRef::TiffBytes(encoded(&float, &tiff(TiffCompression::None))),
            "TiffBytes",
        ),
        (
            RasterRef::JxlBytes(encoded(&float, &jxl_lossless())),
            "JxlBytes",
        ),
    ] {
        let (field, detail) = refused(ConvertRequest {
            grade: Some(raster_mask(source)),
            ..request(base())
        });
        assert_eq!(field, format!("{}.{variant}", invalid_mask_field()));
        assert!(detail.contains("32-bit float"), "{detail}");
    }

    // Two pages: which is the plane is not PIXL's to pick.
    let mut two = std::io::Cursor::new(Vec::new());
    {
        let mut enc = tiff::encoder::TiffEncoder::new(&mut two).unwrap();
        let page = vec![128u8; (W / 2 * H / 2) as usize];
        for _ in 0..2 {
            enc.write_image::<tiff::encoder::colortype::Gray8>(W / 2, H / 2, &page)
                .unwrap();
        }
    }
    let path = write("raster_two_pages.tif", two.get_ref());
    let (field, detail) = refused(ConvertRequest {
        grade: Some(raster_mask(RasterRef::Tiff(path))),
        ..request(base())
    });
    assert_eq!(field, format!("{}.Tiff", invalid_mask_field()));
    assert!(detail.contains("more than one page"), "{detail}");
}

#[test]
fn a_colour_tiff_or_jxl_is_not_a_mask_plane() {
    let rgb = image(W / 2, H / 2, 3, Depth::Eight, |x, _, c| {
        x as f64 / 48.0 * (c + 1) as f64 / 3.0
    });
    for (source, field, format) in [
        (
            RasterRef::TiffBytes(encoded(&rgb, &tiff(TiffCompression::None))),
            "TiffBytes",
            "TIFF",
        ),
        (
            RasterRef::JxlBytes(encoded(&rgb, &jxl_lossless())),
            "JxlBytes",
            "JPEG XL",
        ),
    ] {
        let (got, detail) = refused(ConvertRequest {
            grade: Some(raster_mask(source)),
            ..request(base())
        });
        assert_eq!(got, format!("{}.{field}", invalid_mask_field()));
        assert!(
            detail.contains(&format!("this {format} has 3 channels")),
            "{detail}"
        );
    }
}

/// `limits` refuses a raster from its header, naming the variant, in every
/// format.
#[test]
fn limits_refuse_a_large_raster_by_its_variant_in_every_format() {
    let plane = image(W * 2, H * 2, 1, Depth::Eight, |x, _, _| x as f64 / 192.0);
    for (source, field) in [
        (
            RasterRef::TiffBytes(encoded(&plane, &tiff(TiffCompression::None))),
            "TiffBytes",
        ),
        (
            RasterRef::JxlBytes(encoded(&plane, &jxl_lossless())),
            "JxlBytes",
        ),
    ] {
        let err = convert(ConvertRequest {
            grade: Some(raster_mask(source)),
            limits: Some(Limits {
                max_pixels: u64::from(W * H),
                max_side: 10_000,
            }),
            ..request(base())
        })
        .unwrap_err();
        match err {
            PixlError::TooLarge { field: got, .. } => {
                assert_eq!(got, format!("{}.{field}", too_large_mask_field()))
            }
            other => panic!("expected TooLarge, got {other:?}"),
        }
    }
}

/// The cap is checked before the page check: a large two-page TIFF is
/// `TooLarge` from its first directory's header, not read further.
#[test]
fn limits_refuse_a_large_multi_page_tiff_before_its_pages_are_looked_at() {
    let mut two = std::io::Cursor::new(Vec::new());
    {
        let mut enc = tiff::encoder::TiffEncoder::new(&mut two).unwrap();
        let page = vec![128u8; (W * 2 * H * 2) as usize];
        for _ in 0..2 {
            enc.write_image::<tiff::encoder::colortype::Gray8>(W * 2, H * 2, &page)
                .unwrap();
        }
    }
    let err = convert(ConvertRequest {
        grade: Some(raster_mask(RasterRef::TiffBytes(two.into_inner()))),
        limits: Some(Limits {
            max_pixels: u64::from(W * H),
            max_side: 10_000,
        }),
        ..request(base())
    })
    .unwrap_err();
    match err {
        PixlError::TooLarge { field, .. } => {
            assert_eq!(field, format!("{}.TiffBytes", too_large_mask_field()))
        }
        other => panic!("expected TooLarge, got {other:?}"),
    }
}

/// A TIFF-rooted RAW's first directory (a DNG's, or a reduced-resolution
/// preview) is not one plain picture: refused by the variant, never read as
/// its thumbnail.
#[test]
fn a_raw_container_given_as_a_tiff_is_refused_by_the_variant() {
    use tiff::tags::Tag;
    let page = vec![128u8; (W / 2 * H / 2) as usize];
    for tag in ["DNGVersion", "NewSubfileType"] {
        let mut file = std::io::Cursor::new(Vec::new());
        {
            let mut enc = tiff::encoder::TiffEncoder::new(&mut file).unwrap();
            let mut img = enc
                .new_image::<tiff::encoder::colortype::Gray8>(W / 2, H / 2)
                .unwrap();
            match tag {
                "DNGVersion" => img
                    .encoder()
                    .write_tag(Tag::Unknown(50706), &[1u8, 4, 0, 0][..])
                    .unwrap(),
                // Bit 0: a reduced-resolution copy of another image.
                _ => img.encoder().write_tag(Tag::Unknown(254), 1u32).unwrap(),
            }
            img.write_data(&page).unwrap();
        }
        let (field, detail) = refused(ConvertRequest {
            grade: Some(raster_mask(RasterRef::TiffBytes(file.into_inner()))),
            ..request(base())
        });
        assert_eq!(
            field,
            format!("{}.TiffBytes", invalid_mask_field()),
            "{tag}: {detail}"
        );
        assert!(detail.contains("RAW container"), "{tag}: {detail}");
    }
}

/// A file of the named format the decoder cannot read (cut short here; an
/// animated or a 16-bit-float JPEG XL takes the same path) is refused by the
/// variant's field, never as the decoder's own `Decode` or `Unsupported`.
#[test]
fn an_unreadable_raster_is_refused_by_the_variant_not_the_decoder() {
    let plane = image(W / 2, H / 2, 1, Depth::Eight, |x, _, _| x as f64 / 48.0);
    let cut = |b: Vec<u8>| b[..b.len() / 2].to_vec();
    for (source, field) in [
        (
            RasterRef::PngBytes(cut(encoded(&plane, &png_encode()))),
            "PngBytes",
        ),
        (
            RasterRef::TiffBytes(cut(encoded(&plane, &tiff(TiffCompression::None)))),
            "TiffBytes",
        ),
        (
            RasterRef::JxlBytes(cut(encoded(&plane, &jxl_lossless()))),
            "JxlBytes",
        ),
    ] {
        let (got, detail) = refused(ConvertRequest {
            grade: Some(raster_mask(source)),
            ..request(base())
        });
        assert_eq!(got, format!("{}.{field}", invalid_mask_field()), "{detail}");
    }
}

// The old float-JPEG-XL refusal test is gone: the public `EncodeFile` takes
// JXL at 8 or 16 bits only, so a 32-bit float JXL cannot be made through the
// graph-era API to feed the raster reader.

// The old `analyze` `weights` test is gone: the graph-era `Measure` has no
// weights plane (`docs/engine/graph.md`: analyze's weights were deleted with
// `analyze`). Raster planes are still covered above through the mask, depth,
// overlay and flat-field readers.

// ── Orientation, per input format ───────────────────────────────────────────

/// Four unlike quadrants: no two of the eight orientations look alike.
const QUADRANTS: [u8; 4] = [30, 90, 160, 230];
const OW: u32 = 32;
const OH: u32 = 16;

fn upright(x: u32, y: u32) -> u8 {
    QUADRANTS[(usize::from(y >= OH / 2)) * 2 + usize::from(x >= OW / 2)]
}

/// The stored RGB picture whose EXIF `orientation` shows the upright one:
/// each stored pixel is taken from where the tag says it is displayed.
fn stored(orientation: u16) -> (u32, u32, Vec<u8>) {
    let (w, h) = if orientation < 5 { (OW, OH) } else { (OH, OW) };
    let mut data = Vec::new();
    for y in 0..h {
        for x in 0..w {
            let (dx, dy) = match orientation {
                1 => (x, y),
                2 => (w - 1 - x, y),
                3 => (w - 1 - x, h - 1 - y),
                4 => (x, h - 1 - y),
                5 => (y, x),
                6 => (h - 1 - y, x),
                7 => (h - 1 - y, w - 1 - x),
                _ => (y, w - 1 - x),
            };
            data.extend([upright(dx, dy); 3]);
        }
    }
    (w, h, data)
}

/// A TIFF block that states only the orientation.
fn orientation_exif(orientation: u16) -> Vec<u8> {
    let mut out = b"MM\0*\0\0\0\x08\0\x01\x01\x12\0\x03\0\0\0\x01".to_vec();
    out.extend(orientation.to_be_bytes());
    out.extend([0; 6]);
    out
}

fn png_of(orientation: u16) -> Vec<u8> {
    let (w, h, data) = stored(orientation);
    let mut out = Vec::new();
    let mut encoder = png::Encoder::new(&mut out, w, h);
    encoder.set_color(png::ColorType::Rgb);
    encoder.set_depth(png::BitDepth::Eight);
    let mut writer = encoder.write_header().unwrap();
    writer
        .write_chunk(
            png::chunk::ChunkType(*b"eXIf"),
            &orientation_exif(orientation),
        )
        .unwrap();
    writer.write_image_data(&data).unwrap();
    writer.finish().unwrap();
    out
}

fn jpeg_of(orientation: u16) -> Vec<u8> {
    let (w, h, data) = stored(orientation);
    let mut comp = turbojpeg::Compressor::new().unwrap();
    comp.set_quality(100).unwrap();
    comp.set_subsamp(turbojpeg::Subsamp::None).unwrap();
    let jpeg = comp
        .compress_to_vec(turbojpeg::Image {
            pixels: &data[..],
            width: w as usize,
            pitch: w as usize * 3,
            height: h as usize,
            format: turbojpeg::PixelFormat::RGB,
        })
        .unwrap();
    let app1 = [b"Exif\0\0".as_slice(), &orientation_exif(orientation)].concat();
    let mut out = jpeg[..2].to_vec();
    out.extend([0xFF, 0xE1]);
    out.extend((app1.len() as u16 + 2).to_be_bytes());
    out.extend(app1);
    out.extend(&jpeg[2..]);
    out
}

/// A little-endian, one-strip RGB TIFF with the Orientation tag.
fn tiff_of(orientation: u16) -> Vec<u8> {
    let (w, h, data) = stored(orientation);
    let tags: [(u16, u16, u32, u32); 9] = [
        (256, 4, 1, w),
        (257, 4, 1, h),
        (258, 3, 3, 8 + 2 + 9 * 12 + 4),
        (262, 3, 1, 2),
        (273, 4, 1, 8 + 2 + 9 * 12 + 4 + 6),
        (274, 3, 1, u32::from(orientation)),
        (277, 3, 1, 3),
        (278, 4, 1, h),
        (279, 4, 1, data.len() as u32),
    ];
    let mut out = b"II*\0\x08\0\0\0".to_vec();
    out.extend(9u16.to_le_bytes());
    for (tag, ty, count, value) in tags {
        out.extend(tag.to_le_bytes());
        out.extend(ty.to_le_bytes());
        out.extend(count.to_le_bytes());
        out.extend(value.to_le_bytes());
    }
    out.extend(0u32.to_le_bytes());
    out.extend([8, 0, 8, 0, 8, 0]);
    out.extend(data);
    out
}

/// The orientation fixtures state no colour, so the caller does.
const UNTAGGED: ColorPolicy = ColorPolicy::Assign {
    to: ColorSpaceRef::Srgb,
};

/// `source` rewritten by PIXL's own encoder, tag kept and pixels unturned.
fn rewritten(source: Vec<u8>, input: InputFormat, encode: Encode) -> Vec<u8> {
    let mut req = request(source);
    req.input = input;
    req.encode = encode;
    req.color = UNTAGGED;
    rendered("orientation fixture", req)
}

/// What `probe` states, applied by `framing`, is the upright picture, tagged
/// upright — in every input format, at every orientation. A repacked JPEG
/// comes off libjxl already turned, so it states nothing left to apply.
#[test]
fn every_format_and_orientation_renders_upright() {
    type Make = fn(u16) -> Vec<u8>;
    let webp: Make = |o| {
        let encode = Encode::WebP {
            quality: 100,
            lossless: true,
            method: 3,
        };
        rewritten(png_of(o), InputFormat::Png, encode)
    };
    let jxl: Make = |o| rewritten(png_of(o), InputFormat::Png, jxl_lossless());
    let repack: Make = |o| {
        let encode = Encode::JxlJpegRepack {
            effort: 3,
            threads: 1,
        };
        let mut req = request(jpeg_of(o));
        req.input = InputFormat::Jpeg;
        req.encode = encode;
        transcode(req).unwrap().output.unwrap()
    };
    let formats: [(&str, InputFormat, Make, bool); 6] = [
        ("jpeg", InputFormat::Jpeg, jpeg_of, false),
        ("png", InputFormat::Png, png_of, false),
        ("tiff", InputFormat::Tiff, tiff_of, false),
        ("webp", InputFormat::WebP, webp, false),
        ("jxl pixels", InputFormat::Jxl, jxl, false),
        ("jxl repack", InputFormat::Jxl, repack, true),
    ];
    for (name, input, make, turned) in formats {
        for orientation in 1..=8u16 {
            let case = format!("{name}, orientation {orientation}");
            let source = make(orientation);
            let info = probe(Source::Bytes(source.clone())).unwrap();
            let left = if turned { 1 } else { orientation };
            assert_eq!(info.orientation, left, "{case}");
            assert_eq!(info.exif_orientation, orientation, "{case}");
            let size = if turned || orientation < 5 {
                (OW, OH)
            } else {
                (OH, OW)
            };
            assert_eq!((info.width, info.height), size, "{case}");

            // A host applies framing; a turned source needs none.
            let framings = [
                Some(Framing {
                    orientation: Orientation::from_exif(info.orientation).unwrap(),
                    rotate_degrees: 0.0,
                    rotate_resampler: Resampler::Lanczos3,
                    crop: None,
                    transform: None,
                    outside: None,
                }),
                None,
            ];
            for framing in framings.into_iter().take(if turned { 2 } else { 1 }) {
                let mut req = request(source.clone());
                req.input = input;
                req.framing = framing;
                req.color = UNTAGGED;
                let out = rendered(&case, req);
                let tag = probe(Source::Bytes(out.clone())).unwrap().exif_orientation;
                assert_eq!(tag, 1, "{case}");
                let mut reader = png::Decoder::new(std::io::Cursor::new(out))
                    .read_info()
                    .unwrap();
                let mut pixels = vec![0u8; reader.output_buffer_size().unwrap()];
                let frame = reader.next_frame(&mut pixels).unwrap();
                assert_eq!((frame.width, frame.height), (OW, OH), "{case}");
                let channels = frame.color_type.samples();
                for (i, px) in pixels.chunks_exact(channels).enumerate() {
                    let (x, y) = (i as u32 % OW, i as u32 / OW);
                    assert!(
                        px[0].abs_diff(upright(x, y)) <= 3,
                        "{case}: ({x}, {y}) is {}, not {}",
                        px[0],
                        upright(x, y)
                    );
                }
            }
        }
    }
}
