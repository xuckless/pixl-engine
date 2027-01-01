//! Framing and regions, end to end: orientation, straighten and crop, and a
//! region rendered on its own.
//!
//! Most of these are byte-for-byte comparisons. A crop keeps exactly the
//! pixels it covers, so a cropped conversion is compared with the decoded
//! source (or the full render) cut in the test; a region is graded with masks
//! evaluated over its window of the frame, so its output is compared with the
//! same rectangle of the full render. Only the rotation resamples, and its
//! tests say what it must keep instead.

use pixl_engine::graph::lower::convert::{ConvertGraphReport, Written};
use pixl_engine::graph::lower::masks::mask_to_nodes;
use pixl_engine::graph::nodes::pipeline::decode_file::DecodeFile;
use pixl_engine::graph::nodes::pipeline::framing::Framing as FramingNode;
use pixl_engine::graph::nodes::pipeline::plane_image::PlaneImage;
use pixl_engine::graph::nodes::pipeline::source_metadata::SourceMetadata;
use pixl_engine::graph::nodes::pipeline::{DecodeScale, FileSource, SourceColour};
use pixl_engine::graph::{
    Graph, Input, Node, NodeKind, Output, Placement, Rect, RenderRequest, RenderSpan, Resources,
    Uid, Value, render,
};
use pixl_engine::*;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, OnceLock};

const PNG_RGB: &str = "sfsfs.png"; // 3084x1344 RGBA 8-bit (opaque), assumed sRGB

fn png_chunk(kind: &[u8; 4], data: &[u8]) -> Vec<u8> {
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

fn fixture(name: &str) -> String {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/images")
        .join(name);
    assert!(
        path.exists(),
        "missing fixture {}: these tests run against real images, not synthetic ones",
        path.display()
    );
    if name == "sfsfs.png" {
        static TAGGED: OnceLock<String> = OnceLock::new();
        return TAGGED
            .get_or_init(|| {
                let mut bytes = std::fs::read(&path).unwrap();
                let tail = bytes.split_off(8 + 25);
                bytes.extend_from_slice(&png_chunk(b"cICP", &[1, 13, 0, 1]));
                bytes.extend_from_slice(&tail);
                let out = scratch(&format!("sfsfs_srgb_{}.png", env!("CARGO_CRATE_NAME")));
                std::fs::write(&out, bytes).unwrap();
                out
            })
            .clone();
    }
    path.to_string_lossy().into_owned()
}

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

fn request(source: &str, sink: &str) -> ConvertRequest {
    ConvertRequest {
        source: Source::Path(source.to_string()),
        sink: Sink::Path(sink.to_string()),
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

fn decode_png_bytes(bytes: &[u8]) -> Image {
    let mut decoder = png::Decoder::new(std::io::Cursor::new(bytes));
    decoder.set_transformations(png::Transformations::EXPAND);
    let mut reader = decoder.read_info().unwrap();
    let size = reader.output_buffer_size().unwrap();
    let mut buf = vec![0u8; size];
    let frame = reader.next_frame(&mut buf).unwrap();
    buf.truncate(frame.buffer_size());
    let channels = frame.color_type.samples() as u8;
    let depth = match frame.bit_depth {
        png::BitDepth::Sixteen => Depth::Sixteen,
        _ => Depth::Eight,
    };
    if depth == Depth::Sixteen {
        for pair in buf.as_chunks_mut::<2>().0 {
            pair.swap(0, 1);
        }
    }
    Image {
        width: frame.width,
        height: frame.height,
        channels,
        depth,
        data: buf,
        meta: Meta::default(),
    }
}

fn decode_jpeg_bytes(bytes: &[u8]) -> Image {
    let decoded = turbojpeg::decompress(bytes, turbojpeg::PixelFormat::RGB)
        .unwrap_or_else(|e| panic!("cannot decode jpeg: {e}"));
    let row = decoded.width * 3;
    let mut data = Vec::with_capacity(row * decoded.height);
    for y in 0..decoded.height {
        let start = y * decoded.pitch;
        data.extend_from_slice(&decoded.pixels[start..start + row]);
    }
    Image {
        width: decoded.width as u32,
        height: decoded.height as u32,
        channels: 3,
        depth: Depth::Eight,
        data,
        meta: Meta::default(),
    }
}

fn decoded(path: &str) -> Image {
    decoded_as(path, InputFormat::Png)
}

fn decoded_as(path: &str, input: InputFormat) -> Image {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("cannot read {path}: {e}"));
    match input {
        InputFormat::Png => decode_png_bytes(&bytes),
        InputFormat::Jpeg => decode_jpeg_bytes(&bytes),
        other => panic!("test helper cannot decode {other:?}"),
    }
}

fn encode_png(img: &Image) -> Vec<u8> {
    let color_type = match img.channels {
        1 => png::ColorType::Grayscale,
        2 => png::ColorType::GrayscaleAlpha,
        3 => png::ColorType::Rgb,
        4 => png::ColorType::Rgba,
        n => panic!("png channels {n}"),
    };
    let mut info = png::Info::default();
    info.width = img.width;
    info.height = img.height;
    info.color_type = color_type;
    info.bit_depth = match img.depth {
        Depth::Eight => png::BitDepth::Eight,
        Depth::Sixteen => png::BitDepth::Sixteen,
        Depth::F32 => panic!("f32 png"),
    };
    let mut out = Vec::new();
    let encoder = png::Encoder::with_info(&mut out, info).unwrap();
    let mut writer = encoder.write_header().unwrap();
    if img.depth == Depth::Sixteen {
        let mut be = img.data.clone();
        for pair in be.as_chunks_mut::<2>().0 {
            pair.swap(0, 1);
        }
        writer.write_image_data(&be).unwrap();
    } else {
        writer.write_image_data(&img.data).unwrap();
    }
    writer.finish().unwrap();
    let tail = out.split_off(8 + 25);
    out.extend_from_slice(&png_chunk(b"cICP", &[1, 13, 0, 1]));
    out.extend_from_slice(&tail);
    out
}

fn write_png(name: &str, img: &Image) -> String {
    let path = scratch(name);
    let bytes = encode_png(img);
    std::fs::write(&path, bytes).unwrap();
    path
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
    let mut res = empty_resources();
    res.files.insert("src".into(), Arc::new(bytes.to_vec()));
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
        resources: res,
    })
    .unwrap();
    match &report.outputs[0].1 {
        Value::Measurement(m) => m.downcast_ref::<Meta>().unwrap().clone(),
        other => panic!("expected Meta, got {other:?}"),
    }
}

fn written(r: &ConvertGraphReport) -> Vec<u8> {
    match &r.written {
        Written::Bytes(b) => b.clone(),
        Written::File { path, .. } => std::fs::read(path).unwrap(),
    }
}

fn sink_dims(r: &ConvertGraphReport) -> (u32, u32) {
    let detail = r
        .render
        .nodes
        .iter()
        .find(|n| n.kind == "EncodeFile")
        .and_then(|n| n.detail.as_deref())
        .expect("EncodeFile reports its output");
    let mut it = detail
        .split_whitespace()
        .nth(1)
        .expect("W×H×C")
        .split('×')
        .map(|s| s.parse().unwrap());
    (it.next().unwrap(), it.next().unwrap())
}

fn framing_detail(r: &ConvertGraphReport) -> Option<&str> {
    r.render
        .nodes
        .iter()
        .find(|n| n.kind == "Framing")
        .and_then(|n| n.detail.as_deref())
}

fn debug_num(detail: &str, key: &str) -> f64 {
    let at = detail
        .find(&format!("{key}: "))
        .unwrap_or_else(|| panic!("no {key} in {detail:?}"));
    let rest = &detail[at + key.len() + 2..];
    let end = rest
        .find(|c: char| !(c.is_ascii_digit() || c == '.' || c == '-' || c == 'e'))
        .unwrap_or(rest.len());
    rest[..end]
        .parse()
        .unwrap_or_else(|_| panic!("{key} in {detail:?}"))
}

fn framing(orientation: Orientation, degrees: f32, crop: Option<CropRect>) -> Framing {
    Framing {
        orientation,
        rotate_degrees: degrees,
        rotate_resampler: Resampler::Lanczos3,
        transform: None,
        outside: (degrees != 0.0).then_some(Outside::Refuse),
        crop,
    }
}

fn crop(x: f32, y: f32, width: f32, height: f32) -> CropRect {
    CropRect {
        x,
        y,
        width,
        height,
    }
}

/// Cut a rectangle out of an image, in the test, as the reference.
fn cut(img: &Image, x: u32, y: u32, w: u32, h: u32) -> Vec<u8> {
    let bytes = match img.depth {
        Depth::Eight => 1,
        Depth::Sixteen => 2,
        Depth::F32 => 4,
    };
    let px = img.channels as usize * bytes;
    let stride = img.width as usize * px;
    let mut out = Vec::new();
    for row in y as usize..(y + h) as usize {
        let start = row * stride + x as usize * px;
        out.extend_from_slice(&img.data[start..start + w as usize * px]);
    }
    out
}

fn field_of(r: Result<impl std::fmt::Debug, PixlError>) -> String {
    match r {
        Err(PixlError::InvalidRequest { mut field, .. }) => {
            if let Some(rest) = field.strip_prefix("nodes[")
                && let Some(end) = rest.find("].")
            {
                field = rest[end + 2..].to_string();
            }
            field
        }
        Err(PixlError::Unsupported { operation, .. }) => operation,
        other => panic!("expected a refusal by name, got {other:?}"),
    }
}

// ── Orientation ──────────────────────────────────────────────────────────────

/// A 5x3 card whose every pixel is different: (x, y) is `[40x, 80y, 7 + x + 5y]`.
fn card() -> Image {
    let (w, h) = (5u32, 3u32);
    let mut data = Vec::new();
    for y in 0..h {
        for x in 0..w {
            data.extend_from_slice(&[(40 * x) as u8, (80 * y) as u8, (7 + x + 5 * y) as u8]);
        }
    }
    Image {
        width: w,
        height: h,
        channels: 3,
        depth: Depth::Eight,
        data,
        meta: Meta::default(),
    }
}

fn pixel(img: &Image, x: u32, y: u32) -> [u8; 3] {
    let i = ((y * img.width + x) * 3) as usize;
    [img.data[i], img.data[i + 1], img.data[i + 2]]
}

fn oriented(source: &str, sink: &str, o: Orientation) -> (Image, ConvertGraphReport) {
    let report = convert(ConvertRequest {
        framing: Some(framing(o, 0.0, None)),
        ..request(source, sink)
    })
    .unwrap_or_else(|e| panic!("{o:?}: {e:?}"));
    (decoded(sink), report)
}

/// Every EXIF orientation puts the card's corners where the EXIF
/// specification says a viewer shows them, reports the oriented size as the
/// frame, and its inverse brings the card back byte for byte.
#[test]
fn every_orientation_round_trips_through_convert() {
    use Orientation::*;
    let card = card();
    let source = write_png("framing_card.png", &card);
    let (tl, tr, bl, br) = (
        pixel(&card, 0, 0),
        pixel(&card, 4, 0),
        pixel(&card, 0, 2),
        pixel(&card, 4, 2),
    );
    // Where the source's top-left and top-right corners are shown, as
    // (top-left, top-right, bottom-left, bottom-right) of the output.
    let cases = [
        (Normal, Normal, [tl, tr, bl, br]),
        (FlipHorizontal, FlipHorizontal, [tr, tl, br, bl]),
        (Rotate180, Rotate180, [br, bl, tr, tl]),
        (FlipVertical, FlipVertical, [bl, br, tl, tr]),
        (Transpose, Transpose, [tl, bl, tr, br]),
        (Rotate90, Rotate270, [bl, tl, br, tr]),
        (Transverse, Transverse, [br, tr, bl, tl]),
        (Rotate270, Rotate90, [tr, br, tl, bl]),
    ];
    for (o, inverse, corners) in cases {
        let turned_path = scratch(&format!("framing_card_{o:?}.png"));
        let (turned, report) = oriented(&source, &turned_path, o);
        let (w, h) = if o.swaps_axes() { (3, 5) } else { (5, 3) };
        assert_eq!((turned.width, turned.height), (w, h), "{o:?}");
        if let Some(rect) = report
            .render
            .nodes
            .iter()
            .find(|n| n.kind == "Framing")
            .and_then(|n| n.rect)
        {
            assert_eq!((rect.width, rect.height), (w, h), "{o:?}");
        }
        let got = [
            pixel(&turned, 0, 0),
            pixel(&turned, w - 1, 0),
            pixel(&turned, 0, h - 1),
            pixel(&turned, w - 1, h - 1),
        ];
        assert_eq!(got, corners, "{o:?} put the corners in the wrong places");
        match framing_detail(&report) {
            Some(detail) => {
                assert!(detail.contains(&format!("orientation: {o:?}")), "{detail}");
                assert!(
                    !detail.contains("exif_orientation_reset: true"),
                    "the card has no EXIF to reset"
                );
            }
            // An identity is no node.
            None => assert_eq!(o, Normal),
        }

        let back_path = scratch(&format!("framing_card_{o:?}_back.png"));
        let (back, _) = oriented(&turned_path, &back_path, inverse);
        assert_eq!(
            back.data, card.data,
            "{o:?} then {inverse:?} is not the card"
        );
    }
}

/// A minimal little-endian EXIF block: IFD0 with one tag, Orientation.
fn exif_with_orientation(value: u16) -> Vec<u8> {
    let mut t = Vec::new();
    t.extend_from_slice(b"II*\0");
    t.extend_from_slice(&8u32.to_le_bytes()); // IFD0 at 8
    t.extend_from_slice(&1u16.to_le_bytes()); // one entry
    t.extend_from_slice(&0x0112u16.to_le_bytes());
    t.extend_from_slice(&3u16.to_le_bytes()); // SHORT
    t.extend_from_slice(&1u32.to_le_bytes()); // count 1
    t.extend_from_slice(&value.to_le_bytes());
    t.extend_from_slice(&[0, 0]); // the value field's padding
    t.extend_from_slice(&0u32.to_le_bytes()); // no next IFD
    t
}

/// Insert an APP1 `Exif` segment straight after a JPEG's SOI.
fn with_exif(jpeg: &[u8], exif: &[u8]) -> Vec<u8> {
    assert_eq!(&jpeg[..2], &[0xFF, 0xD8]);
    let mut payload = b"Exif\0\0".to_vec();
    payload.extend_from_slice(exif);
    let len = (payload.len() + 2) as u16;
    let mut out = jpeg[..2].to_vec();
    out.extend_from_slice(&[0xFF, 0xE1]);
    out.extend_from_slice(&len.to_be_bytes());
    out.extend_from_slice(&payload);
    out.extend_from_slice(&jpeg[2..]);
    out
}

/// A JPEG that says "turn me a quarter clockwise", turned by framing: the
/// pixels are upright now, so the output's tag says 1 — and nothing else in
/// the block changed. Without framing the tag travels untouched.
#[test]
fn framing_resets_the_exif_orientation_the_pixels_no_longer_need() {
    // A small JPEG of a real picture: the fixture cut down to 64x48.
    let small = scratch("framing_exif_small.jpg");
    convert(ConvertRequest {
        resize: Resize::Exact {
            width: 64,
            height: 48,
        },
        pixel: PixelSpec {
            depth: Some(Depth::Eight),
            channels: Some(3),
        },
        encode: Encode::Jpeg {
            quality: 90,
            subsampling: Subsampling::Yuv444,
            optimize: false,
            gain_map: None,
        },
        metadata: MetadataPolicy::strip_all(),
        ..request(&fixture(PNG_RGB), &small)
    })
    .unwrap();
    let tagged_bytes = with_exif(&std::fs::read(&small).unwrap(), &exif_with_orientation(6));
    let tagged = scratch("framing_exif_tagged.jpg");
    std::fs::write(&tagged, &tagged_bytes).unwrap();
    let info = probe(Source::Path(tagged.clone())).unwrap();
    assert_eq!(info.orientation, 6, "the test file must say Rotate90");

    let jpeg_request = |sink: &str, framing: Option<Framing>| ConvertRequest {
        input: InputFormat::Jpeg,
        encode: Encode::Jpeg {
            quality: 90,
            subsampling: Subsampling::Yuv444,
            optimize: false,
            gain_map: None,
        },
        // The test's small JPEG was written with metadata stripped, so it
        // states no colour: say sRGB.
        color: ColorPolicy::Assign {
            to: ColorSpaceRef::Srgb,
        },
        framing,
        ..request(&tagged, sink)
    };

    let upright = scratch("framing_exif_upright.jpg");
    let report = convert(jpeg_request(
        &upright,
        Some(framing(
            Orientation::from_exif(info.orientation).unwrap(),
            0.0,
            None,
        )),
    ))
    .unwrap();
    assert_eq!(
        sink_dims(&report),
        (48, 64),
        "a quarter turn swaps the axes"
    );
    let out = probe(Source::Path(upright.clone())).unwrap();
    assert_eq!(
        out.orientation, 1,
        "the pixels are upright, so the tag must say so"
    );
    let out_bytes = std::fs::read(&upright).unwrap();
    assert!(
        meta_of(InputFormat::Jpeg, &out_bytes).exif.is_some(),
        "the EXIF block travelled"
    );
    let detail = framing_detail(&report).expect("framing reports");
    assert!(
        detail.contains("exif_orientation_reset: true"),
        "the report must say the tag was reset: {detail}"
    );
    let out_meta = meta_of(InputFormat::Jpeg, &out_bytes);
    assert_eq!(
        out_meta.exif.as_deref(),
        Some(exif_with_orientation(1).as_slice()),
        "only the orientation value may change"
    );

    // A framing that moves nothing still has the sink rewrite the tag, and
    // the report says so.
    let still = scratch("framing_exif_identity.jpg");
    let report = convert(jpeg_request(
        &still,
        Some(framing(Orientation::Normal, 0.0, None)),
    ))
    .unwrap();
    assert_eq!(probe(Source::Path(still)).unwrap().orientation, 1);
    let detail = framing_detail(&report).expect("framing reports");
    assert!(detail.contains("exif_orientation_reset: true"), "{detail}");

    // Without framing the tag is the file's own business and travels as is.
    let untouched = scratch("framing_exif_untouched.jpg");
    let report = convert(jpeg_request(&untouched, None)).unwrap();
    assert!(framing_detail(&report).is_none());
    assert_eq!(probe(Source::Path(untouched)).unwrap().orientation, 6);
}

// ── Crop ─────────────────────────────────────────────────────────────────────

/// With `Preserve` and nothing else asked for, a crop stays on the integer
/// path: the output is exactly the decoded source's rectangle.
#[test]
fn a_crop_on_the_integer_path_is_the_decoded_source_cut_exactly() {
    let source = decoded(&fixture(PNG_RGB));
    let out = scratch("framing_crop_int.png");
    let report = convert(ConvertRequest {
        framing: Some(framing(
            Orientation::Normal,
            0.0,
            Some(crop(0.1, 0.2, 0.5, 0.3)),
        )),
        ..request(&fixture(PNG_RGB), &out)
    })
    .unwrap();
    // round(0.1 × 3084) = 308, round(0.6 × 3084) = 1850; round(0.2 × 1344) =
    // 269, round(0.5 × 1344) = 672.
    let f = framing_crop(
        framing(Orientation::Normal, 0.0, Some(crop(0.1, 0.2, 0.5, 0.3))),
        3084,
        1344,
    )
    .unwrap();
    assert_eq!((f.x, f.y, f.width, f.height), (308, 269, 1542, 403));
    let info = probe(Source::Path(fixture(PNG_RGB))).unwrap();
    assert_eq!((info.width, info.height), (3084, 1344));
    assert_eq!(sink_dims(&report), (1542, 403));
    let got = decoded(&out);
    assert_eq!((got.width, got.height), (1542, 403));
    assert_eq!(got.data, cut(&source, 308, 269, 1542, 403));
}

fn look() -> Grade {
    Grade {
        layers: vec![GradeLayer {
            name: "look".into(),
            enabled: true,
            opacity: 1.0,
            mask: None,
            blend: Blend::NORMAL,
            stages: vec![srgb_stage(vec![GradeOp::Primary(Primary {
                exposure: 0.4,
                saturation: 1.3,
                contrast: 1.1,
                ..Primary::IDENTITY
            })])],
        }],
    }
}

fn srgb_stage(ops: Vec<GradeOp>) -> GradeStage {
    GradeStage {
        space: GradeSpace::Encoded {
            space: ColorSpaceRef::Srgb,
            intent: RenderingIntent::RelativeColorimetric,
            black_point_compensation: false,
        },
        ops,
    }
}

fn graded(
    name: &str,
    grade: Grade,
    framing: Option<Framing>,
    region: Option<Region>,
) -> (Image, ConvertGraphReport) {
    let out = scratch(name);
    let report = convert(ConvertRequest {
        grade: Some(grade),
        pixel: PixelSpec {
            depth: Some(Depth::Eight),
            channels: Some(3),
        },
        framing,
        region,
        ..request(&fixture(PNG_RGB), &out)
    })
    .unwrap_or_else(|e| panic!("{name}: {e:?}"));
    (decoded(&out), report)
}

/// On the float path the crop happens after the grade, and a grade is a
/// per-pixel function here — so the cropped render is the full render cut.
#[test]
fn a_crop_on_the_float_path_is_the_graded_frame_cut_exactly() {
    let (full, _) = graded("framing_crop_float_full.png", look(), None, None);
    let the_framing = framing(Orientation::Normal, 0.0, Some(crop(0.37, 0.05, 0.4, 0.61)));
    let c = framing_crop(the_framing, 3084, 1344).unwrap();
    let (part, _) = graded(
        "framing_crop_float_part.png",
        look(),
        Some(the_framing),
        None,
    );
    assert_eq!((part.width, part.height), (c.width, c.height));
    assert_eq!(part.data, cut(&full, c.x, c.y, c.width, c.height));
}

// ── Straighten ───────────────────────────────────────────────────────────────

/// A rotation resamples, but a flat picture has nothing to resample: every
/// kernel keeps its colour to within a code value, through linear light and
/// back.
#[test]
fn a_rotated_flat_colour_keeps_its_colour() {
    let (w, h) = (200u32, 150u32);
    let flat = Image {
        width: w,
        height: h,
        channels: 3,
        depth: Depth::Eight,
        data: (0..w * h).flat_map(|_| [200u8, 120, 40]).collect(),
        meta: Meta::default(),
    };
    let source = write_png("framing_flat.png", &flat);
    for kernel in [
        Resampler::Nearest,
        Resampler::Bilinear,
        Resampler::CatmullRom,
        Resampler::Lanczos3,
    ] {
        let out = scratch(&format!("framing_flat_{kernel:?}.png"));
        let report = convert(ConvertRequest {
            framing: Some(Framing {
                rotate_resampler: kernel,
                ..framing(Orientation::Normal, 6.0, Some(crop(0.1, 0.1, 0.8, 0.8)))
            }),
            ..request(&source, &out)
        })
        .unwrap_or_else(|e| panic!("{kernel:?}: {e:?}"));
        assert_eq!(sink_dims(&report), (160, 120));
        let got = decoded(&out);
        for (i, px) in got.data.as_chunks::<3>().0.iter().enumerate() {
            for (v, want) in px.iter().zip([200u8, 120, 40]) {
                assert!(
                    (*v as i32 - want as i32).abs() <= 1,
                    "{kernel:?}: pixel {i} is {px:?}"
                );
            }
        }
    }
}

/// A small straighten on the photograph: the crop comes back in pixels of
/// the canvas, the picture has actually turned, and opaque stays opaque.
#[test]
fn a_small_rotation_of_the_photo_reports_its_crop_in_pixels() {
    let out = scratch("framing_rotate_photo.png");
    let report = convert(ConvertRequest {
        framing: Some(framing(
            Orientation::Normal,
            2.0,
            Some(crop(0.04, 0.04, 0.92, 0.92)),
        )),
        ..request(&fixture(PNG_RGB), &out)
    })
    .unwrap();
    let detail = framing_detail(&report).expect("framing reports");
    assert_eq!(debug_num(detail, "rotate_degrees"), 2.0);
    // round(0.04 × 3084) = 123, round(0.96 × 3084) = 2961; round(0.04 × 1344)
    // = 54, round(0.96 × 1344) = 1290.
    let f = framing_crop(
        framing(Orientation::Normal, 2.0, Some(crop(0.04, 0.04, 0.92, 0.92))),
        3084,
        1344,
    )
    .unwrap();
    assert_eq!((f.x, f.y, f.width, f.height), (123, 54, 2838, 1236));
    assert_eq!(sink_dims(&report), (2838, 1236));
    let info = probe(Source::Path(fixture(PNG_RGB))).unwrap();
    assert_eq!((info.width, info.height), (3084, 1344));

    let got = decoded(&out);
    assert_eq!(got.channels, 4);
    assert!(
        got.data.as_chunks::<4>().0.iter().all(|px| px[3] == 255),
        "an opaque picture turned stays opaque"
    );
    // The same rectangle unrotated is a different picture.
    let source = decoded(&fixture(PNG_RGB));
    let plain = cut(&source, 123, 54, 2838, 1236);
    let moved = got
        .data
        .as_chunks::<4>()
        .0
        .iter()
        .zip(plain.as_chunks::<4>().0)
        .filter(|(a, b)| a != b)
        .count();
    assert!(moved * 2 > 2838 * 1236, "only {moved} pixels moved");
}

// ── Refusals ─────────────────────────────────────────────────────────────────

#[test]
fn framing_and_regions_are_refused_by_name() {
    let src = fixture(PNG_RGB);
    let out = scratch("framing_refused.png");
    let with = |framing: Option<Framing>, region: Option<Region>| ConvertRequest {
        framing,
        region,
        ..request(&src, &out)
    };
    let region = |x, y, width, height, margin| Region {
        x,
        y,
        width,
        height,
        margin,
    };

    // A rotation with no crop has corners with nothing in them.
    assert_eq!(
        field_of(convert(with(
            Some(framing(Orientation::Normal, 3.0, None)),
            None
        ))),
        "framing.crop"
    );
    // A crop that reaches outside the rotated picture.
    assert_eq!(
        field_of(convert(with(
            Some(framing(
                Orientation::Normal,
                3.0,
                Some(crop(0.0, 0.0, 1.0, 1.0))
            )),
            None
        ))),
        "framing.crop"
    );
    assert_eq!(
        field_of(convert(with(
            Some(framing(
                Orientation::Normal,
                50.0,
                Some(crop(0.2, 0.2, 0.5, 0.5))
            )),
            None
        ))),
        "framing.rotate_degrees"
    );
    // On a framed photo a region is of the framed output: 1542 px wide here.
    assert_eq!(
        field_of(convert(with(
            Some(framing(
                Orientation::Normal,
                0.0,
                Some(crop(0.1, 0.1, 0.5, 0.5))
            )),
            Some(region(1500, 0, 100, 100, 0))
        ))),
        "region"
    );
    // A region that does not fit the frame — which is the oriented one.
    assert_eq!(
        field_of(convert(with(None, Some(region(3000, 0, 100, 100, 0))))),
        "region"
    );
    assert_eq!(
        field_of(convert(with(
            Some(framing(Orientation::Rotate90, 0.0, None)),
            Some(region(1300, 0, 100, 100, 0))
        ))),
        "region"
    );
    assert_eq!(
        field_of(convert(with(None, Some(region(0, 0, 0, 10, 0))))),
        "region"
    );

    // Nothing decodes pixels on a bitstream copy or into a DNG.
    let repack = |framing: Option<Framing>, region: Option<Region>, inspect: Option<Inspect>| {
        ConvertRequest {
            input: InputFormat::Jpeg,
            encode: Encode::JxlJpegRepack {
                effort: 7,
                threads: 1,
            },
            framing,
            region,
            inspect,
            ..request(&fixture("jpeg_test.jpeg"), &scratch("framing_refused.jxl"))
        }
    };
    let dng = |framing: Option<Framing>, region: Option<Region>, inspect: Option<Inspect>| {
        ConvertRequest {
            input: InputFormat::Raw,
            encode: Encode::Dng {
                compression: DngCompression::Lossless,
                embed_original: false,
                preview: false,
                thumbnail: false,
                crop: DngCrop::None,
                apply_scaling: false,
                predictor: 1,
                index: 0,
            },
            metadata: MetadataPolicy::dng(),
            framing,
            region,
            inspect,
            ..request(&fixture("raw_test.CR2"), &scratch("framing_refused.dng"))
        }
    };
    // `hdr` is pixel work too: refused, never dropped.
    for request in [repack(None, None, None), dng(None, None, None)] {
        let hdr = Some(HdrWorking {
            reference_white_nits: 203.0,
            peak_nits: 1000.0,
            limit: HdrLimit::Clip,
        });
        assert_eq!(
            field_of(transcode(ConvertRequest { hdr, ..request })),
            "pixel work on a bitstream copy"
        );
    }
    let turn = Some(framing(Orientation::Rotate90, 0.0, None));
    let part = Some(region(0, 0, 10, 10, 0));
    let look = Some(Inspect::LayerMask { layer: 0 });
    type Build = fn(Option<Framing>, Option<Region>, Option<Inspect>) -> ConvertRequest;
    let builders: [Build; 2] = [repack, dng];
    for build in builders {
        for (f, r, i) in [
            (turn, None, None),
            (None, part, None),
            (None, None, look.clone()),
        ] {
            assert_eq!(
                field_of(transcode(build(f, r, i))),
                "pixel work on a bitstream copy"
            );
        }
    }
}

// ── Regions ──────────────────────────────────────────────────────────────────

fn rect(x0: f32, y0: f32, x1: f32, y1: f32) -> Polygon {
    Polygon {
        contours: vec![Contour {
            points: vec![
                Point { x: x0, y: y0 },
                Point { x: x1, y: y0 },
                Point { x: x1, y: y1 },
                Point { x: x0, y: y1 },
            ],
        }],
        fill_rule: FillRule::NonZero,
    }
}

fn masked_look(feather: Feather) -> Grade {
    // A slanted quadrilateral, deliberately off the pixel grid, so the mask
    // has real partial coverage along every edge.
    let shape = Polygon {
        contours: vec![Contour {
            points: vec![
                Point { x: 0.21, y: 0.17 },
                Point { x: 0.73, y: 0.26 },
                Point { x: 0.66, y: 0.83 },
                Point { x: 0.18, y: 0.71 },
            ],
        }],
        fill_rule: FillRule::NonZero,
    };
    Grade {
        layers: vec![
            GradeLayer {
                mask: Some(Mask {
                    components: vec![MaskComponent {
                        shape: MaskShape::Polygon(shape),
                        mode: MaskMode::Add,
                        opacity: 1.0,
                        invert: false,
                        feather,
                        refine: None,
                        smooth: 0.0,
                        contrast: 0.0,
                        shift: 0.0,
                    }],
                    edge: None,
                    invert: false,
                    space: None,
                }),
                ..look().layers[0].clone()
            },
            // And a masked group inside a stage, which crops to its support
            // inside the region's window.
            GradeLayer {
                name: "local".into(),
                enabled: true,
                opacity: 1.0,
                mask: None,
                blend: Blend::NORMAL,
                stages: vec![srgb_stage(vec![GradeOp::Masked {
                    mask: Mask {
                        components: vec![MaskComponent {
                            shape: MaskShape::Polygon(rect(0.3, 0.3, 0.45, 0.6)),
                            mode: MaskMode::Add,
                            opacity: 1.0,
                            invert: false,
                            feather,
                            refine: None,
                            smooth: 0.0,
                            contrast: 0.0,
                            shift: 0.0,
                        }],
                        edge: None,
                        invert: false,
                        space: None,
                    },
                    opacity: 0.8,
                    ops: vec![GradeOp::Primary(Primary {
                        saturation: 0.2,
                        ..Primary::IDENTITY
                    })],
                }])],
            },
        ],
    }
}

/// A region of a pointwise grade with hard-edged masks is the same
/// rectangle of the full render, byte for byte: the masks are evaluated over
/// the region's window of the frame, in frame coordinates.
#[test]
fn a_region_with_hard_masks_is_the_full_render_cut_exactly() {
    let grade = masked_look(Feather::NONE);
    let (full, _) = graded("framing_region_full.png", grade.clone(), None, None);
    let info = probe(Source::Path(fixture(PNG_RGB))).unwrap();
    assert_eq!((info.width, info.height), (3084, 1344));
    for (x, y, w, h) in [(700u32, 350u32, 900u32, 500u32), (650, 300, 640, 480)] {
        let (part, _) = graded(
            &format!("framing_region_{x}.png"),
            grade.clone(),
            None,
            Some(Region {
                x,
                y,
                width: w,
                height: h,
                margin: 0,
            }),
        );
        assert_eq!((part.width, part.height), (w, h));
        assert_eq!(part.data, cut(&full, x, y, w, h), "region at {x},{y}");
    }
}

/// A feather is a spatial operation: it sees the region and its margin. With
/// a margin at least the feather's reach, nothing the region outputs can tell.
#[test]
fn a_region_with_feathered_masks_and_enough_margin_is_the_full_render_cut_exactly() {
    // 0.01 of the 1344 px side is 13 px; three box passes reach 39.
    let feather = Feather {
        radius: 0.01,
        edge: FeatherEdge::Zero,
    };
    let grade = masked_look(feather);
    let (full, _) = graded("framing_region_feather_full.png", grade.clone(), None, None);
    let (x, y, w, h) = (600u32, 250u32, 1000u32, 700u32);
    let (part, _) = graded(
        "framing_region_feather_part.png",
        grade,
        None,
        Some(Region {
            x,
            y,
            width: w,
            height: h,
            margin: 0,
        }),
    );
    assert_eq!(part.data, cut(&full, x, y, w, h));
}

/// `threads` changes how the work is cut, never a sample: a straighten and a
/// feathered masked grade on one thread and on six give the same bytes.
#[test]
fn the_thread_count_changes_no_sample() {
    let render = |threads: u32| {
        let out = scratch(&format!("framing_threads_{threads}.png"));
        convert(ConvertRequest {
            grade: Some(masked_look(Feather {
                radius: 0.02,
                edge: FeatherEdge::Extend,
            })),
            framing: Some(framing(
                Orientation::Normal,
                -1.5,
                Some(crop(0.05, 0.05, 0.9, 0.9)),
            )),
            threads,
            limits: None,
            ..request(&fixture(PNG_RGB), &out)
        })
        .unwrap();
        decoded(&out).data
    };
    assert!(render(1) == render(6), "six threads changed the output");
}

/// A qualifier blurs its key with the same exact box filter, so it too
/// renders a region exactly once the margin covers its reach (three passes
/// of `blur_radius`).
#[test]
fn a_region_with_a_blurred_qualifier_and_enough_margin_is_the_full_render_cut_exactly() {
    let grade = Grade {
        layers: vec![GradeLayer {
            stages: vec![srgb_stage(vec![GradeOp::Qualifier {
                key: HslKey {
                    hue: None,
                    saturation: None,
                    luma: Some(KeyBand {
                        centre: 0.5,
                        width: 0.4,
                        softness: 0.2,
                    }),
                    blur_radius: 5,
                    invert: false,
                },
                correction: Primary {
                    exposure: 0.7,
                    saturation: 1.4,
                    ..Primary::IDENTITY
                },
                smoothing: None,
            }])],
            ..look().layers[0].clone()
        }],
    };
    let (full, _) = graded("framing_region_key_full.png", grade.clone(), None, None);
    let (x, y, w, h) = (1100u32, 400u32, 700u32, 450u32);
    let (part, _) = graded(
        "framing_region_key_part.png",
        grade,
        None,
        Some(Region {
            x,
            y,
            width: w,
            height: h,
            margin: 0,
        }),
    );
    assert_eq!(part.data, cut(&full, x, y, w, h));
}

/// A qualifier whose key selects every pixel of a flat frame, blurred.
fn select_all_key(blur_radius: u32) -> Grade {
    Grade {
        layers: vec![GradeLayer {
            stages: vec![srgb_stage(vec![GradeOp::Qualifier {
                key: HslKey {
                    hue: None,
                    saturation: None,
                    luma: Some(KeyBand {
                        centre: 0.5,
                        width: 1.0,
                        softness: 0.0,
                    }),
                    blur_radius,
                    invert: false,
                },
                correction: Primary {
                    exposure: 0.5,
                    ..Primary::IDENTITY
                },
                smoothing: None,
            }])],
            ..look().layers[0].clone()
        }],
    }
}

/// Where a region's context stops short of the frame there is picture beyond
/// it, and the key's blur averages the taps it has there rather than fading
/// the selection out as if the picture ended. So on a flat frame whose key
/// selects everything, a region away from the frame's edges is the full
/// render cut even with no margin at all.
#[test]
fn a_regions_inner_edges_do_not_fade_a_qualifiers_key() {
    let flat = Image {
        width: 300,
        height: 200,
        channels: 3,
        depth: Depth::Eight,
        data: vec![100; 300 * 200 * 3],
        meta: Meta::default(),
    };
    let src = write_png("framing_flat_grey.png", &flat);
    let render = |name: &str, region: Option<Region>| {
        let out = scratch(name);
        convert(ConvertRequest {
            grade: Some(select_all_key(10)),
            region,
            ..request(&src, &out)
        })
        .unwrap_or_else(|e| panic!("{name}: {e:?}"));
        decoded(&out)
    };
    let full = render("framing_flat_key_full.png", None);
    // 60 px from every frame edge, beyond the blur's 30 px reach.
    let (x, y, w, h) = (100u32, 60u32, 80u32, 60u32);
    let part = render(
        "framing_flat_key_part.png",
        Some(Region {
            x,
            y,
            width: w,
            height: h,
            margin: 0,
        }),
    );
    let want = cut(&full, x, y, w, h);
    assert!(
        want.iter().all(|&v| v == want[0]) && want[0] > 100,
        "the full render is uniformly brightened here"
    );
    assert_eq!(part.data, want);
}

/// The key's blur is the feather's exact filter on the caller's threads, so
/// the thread count changes no sample.
#[test]
fn a_blurred_qualifier_is_the_same_at_any_thread_count() {
    let grade = Grade {
        layers: vec![GradeLayer {
            stages: vec![srgb_stage(vec![GradeOp::Qualifier {
                key: HslKey {
                    hue: None,
                    saturation: None,
                    luma: Some(KeyBand {
                        centre: 0.5,
                        width: 0.4,
                        softness: 0.2,
                    }),
                    blur_radius: 9,
                    invert: false,
                },
                correction: Primary {
                    exposure: 0.7,
                    ..Primary::IDENTITY
                },
                smoothing: None,
            }])],
            ..look().layers[0].clone()
        }],
    };
    let render = |threads: u32| {
        let out = scratch(&format!("framing_key_threads_{threads}.png"));
        convert(ConvertRequest {
            grade: Some(grade.clone()),
            threads,
            limits: None,
            ..request(&fixture(PNG_RGB), &out)
        })
        .unwrap();
        decoded(&out).data
    };
    assert!(render(1) == render(7), "seven threads changed the output");
}

/// `blur_radius` is limited by the frame, not by the buffer a region
/// renders: a small region accepts what the full render accepts, and a
/// radius the frame cannot take is refused by name before a pixel moves.
#[test]
fn a_qualifiers_blur_radius_is_checked_against_the_frame() {
    let region = Region {
        x: 1500,
        y: 600,
        width: 40,
        height: 40,
        margin: 0,
    };
    // 30 is more than half of the 40 px region, and well within the frame.
    let (part, _) = graded(
        "framing_small_region_key.png",
        select_all_key(30),
        None,
        Some(region),
    );
    assert_eq!((part.width, part.height), (40, 40));

    // Half of the frame's 1344 px shorter side is 672.
    for region in [None, Some(region)] {
        let out = scratch("never.png");
        let field = field_of(convert(ConvertRequest {
            grade: Some(select_all_key(673)),
            region,
            ..request(&fixture(PNG_RGB), &out)
        }));
        assert!(
            field.ends_with("ops[0].key.blur_radius"),
            "region {region:?}: refused as {field}"
        );
    }
}

/// The region's context is its output grown by the margin and stopped at
/// the frame's edges; the output is the region itself.
#[test]
fn a_regions_context_stops_at_the_frame() {
    let grade = look();
    let (full, _) = graded("framing_region_ctx_full.png", grade.clone(), None, None);
    let cases = [
        (0u32, 0u32, 200u32, 100u32),
        (2984, 1244, 100, 100),
        (1000, 500, 300, 200),
        (10, 1300, 3000, 44),
    ];
    for (x, y, w, h) in cases {
        let (part, _) = graded(
            &format!("framing_region_ctx_{x}_{y}.png"),
            grade.clone(),
            None,
            Some(Region {
                x,
                y,
                width: w,
                height: h,
                margin: 0,
            }),
        );
        assert_eq!((part.width, part.height), (w, h));
        assert_eq!(part.data, cut(&full, x, y, w, h), "region {x},{y}");
    }
}

/// A region is output at 1:1 unless a resize says otherwise, and the resize
/// is of the region.
#[test]
fn a_region_resizes_as_the_output_it_is() {
    let out = scratch("framing_region_resized.png");
    let report = convert(ConvertRequest {
        region: Some(Region {
            x: 100,
            y: 100,
            width: 400,
            height: 300,
            margin: 0,
        }),
        resize: Resize::Scale { factor: 0.5 },
        ..request(&fixture(PNG_RGB), &out)
    })
    .unwrap();
    assert_eq!(sink_dims(&report), (200, 150));
    let got = decoded(&out);
    assert_eq!((got.width, got.height), (200, 150));
}

// ── A region of a framed photo ───────────────────────────────────────────────

/// A look with a hard mask and a feathered one, in frame coordinates: the
/// grade a region runs over its context, before framing.
fn region_look() -> Grade {
    let rect = |x0: f32, y0: f32, x1: f32, y1: f32| Polygon {
        contours: vec![Contour {
            points: vec![
                Point { x: x0, y: y0 },
                Point { x: x1, y: y0 },
                Point { x: x1, y: y1 },
                Point { x: x0, y: y1 },
            ],
        }],
        fill_rule: FillRule::NonZero,
    };
    Grade {
        layers: vec![GradeLayer {
            name: "look".into(),
            enabled: true,
            opacity: 1.0,
            mask: Some(Mask {
                components: vec![
                    MaskComponent {
                        shape: MaskShape::Polygon(rect(0.05, 0.05, 0.55, 0.6)),
                        mode: MaskMode::Add,
                        opacity: 1.0,
                        invert: false,
                        // 7 px on the 1344 px side: reaches 21 px.
                        feather: Feather {
                            radius: 0.005,
                            edge: FeatherEdge::Zero,
                        },
                        refine: None,
                        smooth: 0.0,
                        contrast: 0.0,
                        shift: 0.0,
                    },
                    MaskComponent {
                        shape: MaskShape::Polygon(rect(0.3, 0.3, 0.9, 0.9)),
                        mode: MaskMode::Add,
                        opacity: 0.5,
                        invert: false,
                        feather: Feather::NONE,
                        refine: None,
                        smooth: 0.0,
                        contrast: 0.0,
                        shift: 0.0,
                    },
                ],
                edge: None,
                invert: false,
                space: None,
            }),
            blend: Blend::NORMAL,
            stages: vec![srgb_stage(vec![GradeOp::Primary(Primary {
                exposure: 0.6,
                saturation: 1.4,
                ..Primary::IDENTITY
            })])],
        }],
    }
}

/// A framed render as raw samples: the whole output, or a region of it. A
/// mask's coverage plane goes through the graph's `PlaneImage` and `Framing`
/// nodes, as the picture does.
fn framed_samples(
    framing: Framing,
    lens: Option<LensCorrection>,
    region: Option<Region>,
    inspect: bool,
) -> (Vec<u8>, u32, u32) {
    if inspect {
        assert!(lens.is_none());
        let decode = Uid(1);
        let mut nodes = vec![Node {
            uid: decode,
            name: "source".into(),
            kind: NodeKind::DecodeFile(DecodeFile {
                source: FileSource::Path(fixture(PNG_RGB)),
                input: InputFormat::Png,
                colour: SourceColour::Embedded,
                gain_map: None,
                scale: DecodeScale::Full,
            }),
            curves: Vec::new(),
            inputs: Vec::new(),
        }];
        let mask = region_look().layers[0].mask.clone().expect("a mask");
        let plane = mask_to_nodes(
            &mask,
            Uid::derive(Uid(0), "framing_test_mask"),
            decode,
            &mut nodes,
        )
        .unwrap();
        let image = Uid(2);
        nodes.push(Node {
            uid: image,
            name: "plane_image".into(),
            kind: NodeKind::PlaneImage(PlaneImage {}),
            curves: Vec::new(),
            inputs: vec![Input {
                port: "plane".into(),
                from: plane,
            }],
        });
        let framed = Uid(3);
        nodes.push(Node {
            uid: framed,
            name: "framing".into(),
            kind: NodeKind::Framing(FramingNode {
                framing,
                exif_orientation_reset: false,
            }),
            curves: Vec::new(),
            inputs: vec![Input {
                port: "image".into(),
                from: image,
            }],
        });
        let report = render(RenderRequest {
            graph: Graph {
                nodes,
                outputs: vec![Output {
                    name: "plane".into(),
                    from: framed,
                }],
            },
            outputs: vec!["plane".into()],
            at: Time::ZERO,
            span: RenderSpan::Instant,
            roi: region.map(|r| Rect::new(r.x as i64, r.y as i64, r.width, r.height)),
            scale: Rational { num: 1, den: 1 },
            placement: Placement::Cpu,
            threads: pixl_engine::Threads::Scoped(7),
            limits: None,
            cancel: None,
            cache: None,
            resources: empty_resources(),
        })
        .unwrap_or_else(|e| panic!("{e:?}"));
        let img = match &report.outputs[0].1 {
            Value::Image(img) => img,
            other => panic!("expected an image, got {other:?}"),
        };
        let data = img
            .rgb
            .cpu()
            .unwrap()
            .iter()
            .flat_map(|v| v.to_ne_bytes())
            .collect();
        return (data, img.rect.width, img.rect.height);
    }
    let alpha = framing.outside == Some(Outside::Transparent);
    let report = convert(ConvertRequest {
        sink: Sink::Bytes,
        encode: Encode::Pixels {
            sample: PixelSample::U16,
        },
        pixel: PixelSpec {
            depth: Some(Depth::Sixteen),
            channels: Some(if alpha { 4 } else { 3 }),
        },
        metadata: MetadataPolicy::preserve_all(),
        grade: Some(region_look()),
        framing: Some(framing),
        lens,
        region,
        inspect: None,
        threads: 7,
        limits: None,
        ..request(&fixture(PNG_RGB), "")
    })
    .unwrap_or_else(|e| panic!("{e:?}"));
    let (w, h) = sink_dims(&report);
    let samples = written(&report);
    (samples, w, h)
}

/// `region` of a full render of `w` samples a row (`px` bytes a pixel).
fn cut_bytes(full: &[u8], w: u32, px: usize, r: &Region) -> Vec<u8> {
    let mut out = Vec::new();
    for y in r.y..r.y + r.height {
        let start = (y as usize * w as usize + r.x as usize) * px;
        out.extend_from_slice(&full[start..start + r.width as usize * px]);
    }
    out
}

fn assert_region_is_the_cut(
    what: &str,
    framing: Framing,
    lens: Option<LensCorrection>,
    regions: &[Region],
    inspect: bool,
) {
    let (full, fw, _fh) = framed_samples(framing, lens.clone(), None, inspect);
    for r in regions {
        let (part, pw, ph) = framed_samples(framing, lens.clone(), Some(*r), inspect);
        assert_eq!((pw, ph), (r.width, r.height), "{what}");
        let px = part.len() / (pw * ph) as usize;
        assert!(
            part == cut_bytes(&full, fw, px, r),
            "{what}: the region at {},{} is not the full framed render cut",
            r.x,
            r.y
        );
    }
}

fn region_at(x: u32, y: u32, width: u32, height: u32) -> Region {
    Region {
        x,
        y,
        width,
        height,
        margin: 0,
    }
}

/// The decided semantics: a region of a straightened photo is a rectangle of
/// the framed output, and it is the full framed render cut, byte for byte,
/// for every kernel and every `Outside` mode — at a corner, where the warp
/// reaches the frame's edge (and, with `Transparent`, past it), and inside.
#[test]
fn a_region_of_a_straightened_photo_is_the_full_framed_render_cut() {
    for kernel in [
        Resampler::Nearest,
        Resampler::Bilinear,
        Resampler::CatmullRom,
        Resampler::Lanczos3,
    ] {
        for (outside, stated) in [
            (Outside::Crop, crop(0.0, 0.0, 1.0, 1.0)),
            (Outside::Transparent, crop(0.0, 0.0, 1.0, 1.0)),
            (Outside::Refuse, crop(0.1, 0.1, 0.8, 0.8)),
        ] {
            let framing = Framing {
                orientation: Orientation::Normal,
                rotate_degrees: 2.5,
                rotate_resampler: kernel,
                transform: None,
                outside: Some(outside),
                crop: Some(stated),
            };
            assert_region_is_the_cut(
                &format!("{kernel:?} {outside:?}"),
                framing,
                None,
                &[region_at(0, 0, 300, 200), region_at(700, 300, 260, 180)],
                false,
            );
        }
    }
}

/// A crop alone resamples nothing: the region's context is cut from the
/// frame and its output is the crop's part, exactly.
#[test]
fn a_region_of_a_cropped_photo_is_the_full_cropped_render_cut() {
    assert_region_is_the_cut(
        "crop",
        framing(Orientation::Normal, 0.0, Some(crop(0.2, 0.1, 0.6, 0.7))),
        None,
        &[region_at(0, 0, 200, 150), region_at(1500, 800, 350, 140)],
        false,
    );
}

/// Through a lens: the lens's warp reads the context framing's warp needs,
/// and the region is still the full render cut.
#[test]
fn a_region_of_a_straightened_photo_through_a_lens_is_the_full_render_cut() {
    let lens = LensCorrection {
        distortion: Some(Distortion {
            model: DistortionModel::Poly3 { k1: -0.04 },
            geometry: LensGeometry {
                centre: Point { x: 0.5, y: 0.5 },
                unit: RadiusUnit::HalfDiagonal,
            },
            amount: 1.0,
            scale: 1.0,
        }),
        lateral_ca: None,
        vignetting: None,
        outside: Some(Outside::Crop),
        resampler: Some(Resampler::Lanczos3),
        flat_field: None,
    };
    assert_region_is_the_cut(
        "lens",
        Framing {
            orientation: Orientation::Normal,
            rotate_degrees: -1.5,
            rotate_resampler: Resampler::CatmullRom,
            transform: None,
            outside: Some(Outside::Crop),
            crop: Some(crop(0.0, 0.0, 1.0, 1.0)),
        },
        Some(lens),
        &[region_at(0, 0, 240, 160), region_at(900, 400, 300, 220)],
        false,
    );
}

/// A mask's coverage plane is framed like the picture, so a region of it is
/// the full plane cut too.
#[test]
fn a_region_of_a_framed_coverage_plane_is_the_full_plane_cut() {
    assert_region_is_the_cut(
        "inspect",
        Framing {
            orientation: Orientation::Normal,
            rotate_degrees: 4.0,
            rotate_resampler: Resampler::Bilinear,
            transform: None,
            outside: Some(Outside::Crop),
            crop: Some(crop(0.0, 0.0, 1.0, 1.0)),
        },
        None,
        &[region_at(100, 50, 400, 300)],
        true,
    );
}

/// Every EXIF orientation, plain, cropped, straightened and through a lens:
/// a region is the whole render cut, to the bit. Without a resample the
/// whole render is the permutation the EXIF specification states.
#[test]
fn every_orientation_renders_a_region_as_the_full_render_cut() {
    use Orientation::*;
    let (w, h) = (48u32, 32u32);
    let mut data = Vec::new();
    for y in 0..h {
        for x in 0..w {
            data.extend_from_slice(&[(5 * x) as u8, (7 * y) as u8, ((x * y) % 251) as u8]);
        }
    }
    let src = Image {
        width: w,
        height: h,
        channels: 3,
        depth: Depth::Eight,
        data,
        meta: Meta::default(),
    };
    let source = write_png("framing_matrix.png", &src);
    let lens = LensCorrection {
        distortion: Some(Distortion {
            model: DistortionModel::Poly3 { k1: 0.04 },
            geometry: LensGeometry {
                centre: Point { x: 0.5, y: 0.5 },
                unit: RadiusUnit::HalfDiagonal,
            },
            amount: 1.0,
            scale: 1.0,
        }),
        lateral_ca: None,
        vignetting: None,
        outside: Some(Outside::Crop),
        resampler: Some(Resampler::Bilinear),
        flat_field: None,
    };
    for o in [
        Normal,
        FlipHorizontal,
        Rotate180,
        FlipVertical,
        Transpose,
        Rotate90,
        Transverse,
        Rotate270,
    ] {
        let straightened = Framing {
            outside: Some(Outside::Crop),
            ..framing(o, 7.0, None)
        };
        for (name, stated, optics) in [
            ("plain", framing(o, 0.0, None), None),
            (
                "crop",
                framing(o, 0.0, Some(crop(0.125, 0.25, 0.75, 0.5))),
                None,
            ),
            ("straighten", straightened, None),
            ("lens", framing(o, 0.0, None), Some(lens.clone())),
        ] {
            let what = format!("{o:?} {name}");
            let sink = scratch(&format!("framing_matrix_{o:?}_{name}.png"));
            let request_of = |part| ConvertRequest {
                framing: Some(stated),
                lens: optics.clone(),
                region: part,
                ..request(&source, &sink)
            };
            convert(request_of(None)).unwrap_or_else(|e| panic!("{what}: {e:?}"));
            let whole = decoded(&sink);
            if name == "plain" {
                let (w, h) = (w as usize, h as usize);
                for dy in 0..whole.height as usize {
                    for dx in 0..whole.width as usize {
                        // The source pixel shown at (dx, dy).
                        let (sx, sy) = match o {
                            Normal => (dx, dy),
                            FlipHorizontal => (w - 1 - dx, dy),
                            Rotate180 => (w - 1 - dx, h - 1 - dy),
                            FlipVertical => (dx, h - 1 - dy),
                            Transpose => (dy, dx),
                            Rotate90 => (dy, h - 1 - dx),
                            Transverse => (w - 1 - dy, h - 1 - dx),
                            Rotate270 => (w - 1 - dy, dx),
                        };
                        assert_eq!(
                            pixel(&whole, dx as u32, dy as u32),
                            pixel(&src, sx as u32, sy as u32),
                            "{what}: ({dx}, {dy})"
                        );
                    }
                }
            }
            let (ow, oh) = (whole.width, whole.height);
            let (rw, rh) = (ow / 3, oh / 3);
            for (x, y) in [
                (0, 0),
                (ow - rw, 0),
                (0, oh - rh),
                (ow - rw, oh - rh),
                (rw, rh),
            ] {
                convert(request_of(Some(region_at(x, y, rw, rh))))
                    .unwrap_or_else(|e| panic!("{what} at ({x}, {y}): {e:?}"));
                assert_eq!(
                    decoded(&sink).data,
                    cut(&whole, x, y, rw, rh),
                    "{what} at ({x}, {y})"
                );
            }
        }
    }
}
