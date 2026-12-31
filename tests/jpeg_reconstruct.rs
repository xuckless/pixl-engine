//! `EnhanceStep::JpegReconstruct` against real and synthetic JPEGs.
//!
//! The JPEGs under test are made by PIXL's own encoder from crops of the
//! 16-bit PNG fixture, so the 16-bit crop is the truth a reconstruction is
//! measured against; `jpeg_test.jpeg` is the large 4:2:0 file. A
//! missing fixture fails the test — it never silently skips.

use pixl_engine::graph::lower::convert::{ConvertGraphReport, Written};
use pixl_engine::graph::nodes::pipeline::FileSource;
use pixl_engine::graph::nodes::pipeline::source_metadata::SourceMetadata;
use pixl_engine::graph::{
    Graph, Node, NodeKind, Output, Placement, RenderRequest, RenderSpan, Resources, Uid, Value,
    render,
};
use pixl_engine::*;
use std::collections::HashMap;
use std::io::Write;
use std::path::PathBuf;
use std::sync::{Arc, OnceLock};

const JPEG: &str = "jpeg_test.jpeg"; // 6000x4000 baseline 4:2:0, Display P3 ICC
const PNG_16BIT: &str = "png_test.png"; // 3000x2000 RGB 16-bit

fn fixture(name: &str) -> String {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/images")
        .join(name);
    assert!(
        path.exists(),
        "missing fixture {}: these tests run against real images",
        path.display()
    );
    path.to_string_lossy().into_owned()
}

fn png16() -> Encode {
    Encode::Png {
        compression: PngCompression::Fast,
        filter: PngFilter::NoFilter,
    }
}

fn jpeg_encode(quality: u8, subsampling: Subsampling) -> Encode {
    Encode::Jpeg {
        quality,
        subsampling,
        optimize: false,
        gain_map: None,
    }
}

fn request(source: Source, input: InputFormat, encode: Encode) -> ConvertRequest {
    ConvertRequest {
        source,
        sink: Sink::Bytes,
        input,
        resize: Resize::None,
        resampler: Resampler::Lanczos3,
        pixel: PixelSpec::keep(),
        encode,
        metadata: MetadataPolicy::strip_all(),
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

fn step(
    iterations: u32,
    second_order: f32,
    fidelity: f32,
    chroma: Option<ChromaUpsample>,
) -> EnhanceStep {
    EnhanceStep::JpegReconstruct(JpegReconstruct {
        iterations,
        second_order,
        fidelity,
        chroma,
    })
}

/// A 1536×1024 crop of the 16-bit fixture as 16-bit PNG bytes: the truth.
/// Made once per test process.
fn truth_png() -> &'static [u8] {
    static CROP: OnceLock<Vec<u8>> = OnceLock::new();
    CROP.get_or_init(|| {
        let mut r = request(Source::Path(fixture(PNG_16BIT)), InputFormat::Png, png16());
        r.metadata = MetadataPolicy::preserve_all();
        r.framing = Some(Framing {
            orientation: Orientation::Normal,
            rotate_degrees: 0.0,
            rotate_resampler: Resampler::Bilinear,
            transform: None,
            outside: None,
            crop: Some(CropRect {
                x: 0.25,
                y: 0.488,
                width: 0.512,
                height: 0.512,
            }),
        });
        let report = convert(r).expect("crop the fixture");
        written(report)
    })
}

fn written(report: ConvertGraphReport) -> Vec<u8> {
    match report.written {
        Written::Bytes(bytes) => bytes,
        Written::File { path, .. } => panic!("expected Sink::Bytes, wrote {path}"),
    }
}

fn written_bytes(report: &ConvertGraphReport) -> &[u8] {
    match &report.written {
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

/// A grey profile with the sRGB curve, for a one-channel synthetic PNG.
fn grey_srgb_icc() -> Vec<u8> {
    let d65 = lcms2::CIExyY {
        x: 0.3127,
        y: 0.3290,
        Y: 1.0,
    };
    let curve = lcms2::ToneCurve::new_parametric(
        4,
        &[2.4, 1.0 / 1.055, 0.055 / 1.055, 1.0 / 12.92, 0.04045],
    )
    .unwrap();
    lcms2::Profile::new_gray(&d65, &curve)
        .unwrap()
        .icc()
        .unwrap()
}

/// A PNG of `img`, tagged sRGB (or grey with an sRGB-curve ICC) so Preserve
/// reads it.
fn encode_png_tagged(img: &Image) -> Vec<u8> {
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
    if img.channels <= 2 {
        let icc = grey_srgb_icc();
        let mut iccp = b"grey\0\0".to_vec();
        let mut z = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
        z.write_all(&icc).unwrap();
        iccp.extend_from_slice(&z.finish().unwrap());
        out.extend_from_slice(&png_chunk(b"iCCP", &iccp));
    } else {
        out.extend_from_slice(&png_chunk(b"cICP", &[1, 13, 0, 1]));
    }
    out.extend_from_slice(&tail);
    out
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
    // A grey JPEG decodes grey (one channel), as PIXL's own decoder reads
    // it; RGB would replicate the luma and misstate the channel count.
    let grey = turbojpeg::read_header(bytes)
        .map(|h| h.subsamp == turbojpeg::Subsamp::Gray)
        .unwrap_or(false);
    let (format, channels) = if grey {
        (turbojpeg::PixelFormat::GRAY, 1usize)
    } else {
        (turbojpeg::PixelFormat::RGB, 3)
    };
    let decoded =
        turbojpeg::decompress(bytes, format).unwrap_or_else(|e| panic!("cannot decode jpeg: {e}"));
    let row = decoded.width * channels;
    let mut data = Vec::with_capacity(row * decoded.height);
    for y in 0..decoded.height {
        let start = y * decoded.pitch;
        data.extend_from_slice(&decoded.pixels[start..start + row]);
    }
    Image {
        width: decoded.width as u32,
        height: decoded.height as u32,
        channels: channels as u8,
        depth: Depth::Eight,
        data,
        meta: Meta::default(),
    }
}

fn decode(bytes: &[u8], input: InputFormat) -> Image {
    match input {
        InputFormat::Png => decode_png_bytes(bytes),
        InputFormat::Jpeg => decode_jpeg_bytes(bytes),
        other => panic!("test helper cannot decode {other:?}"),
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
    let mut resources = Resources {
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
    };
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

/// PNG bytes (any depth) to a JPEG made by PIXL's encoder: 8 bits, `grey`
/// folds to one channel.
fn make_jpeg(png: &[u8], quality: u8, subsampling: Subsampling, grey: bool) -> Vec<u8> {
    let source = if grey {
        let img = decode(png, InputFormat::Png);
        let (w, h) = (img.width as usize, img.height as usize);
        let ch = img.channels as usize;
        let mut luma = Vec::with_capacity(w * h);
        for p in 0..w * h {
            let mut v = 0.0;
            for (c, weight) in [0.2126, 0.7152, 0.0722]
                .into_iter()
                .take(3.min(ch))
                .enumerate()
            {
                let code = match img.depth {
                    Depth::Eight => img.data[p * ch + c] as f64,
                    Depth::Sixteen => {
                        let i = (p * ch + c) * 2;
                        u16::from_ne_bytes([img.data[i], img.data[i + 1]]) as f64 / 257.0
                    }
                    Depth::F32 => panic!("a 32-bit float truth has no 8-bit grey"),
                };
                v += weight * code;
            }
            luma.push(v.round().clamp(0.0, 255.0) as u8);
        }
        let grey = Image {
            width: img.width,
            height: img.height,
            channels: 1,
            depth: Depth::Eight,
            data: luma,
            meta: Meta::default(),
        };
        encode_png_tagged(&grey)
    } else {
        png.to_vec()
    };
    let mut r = request(
        Source::Bytes(source),
        InputFormat::Png,
        jpeg_encode(quality, subsampling),
    );
    r.metadata = MetadataPolicy::preserve_all();
    r.pixel = PixelSpec {
        depth: Some(Depth::Eight),
        channels: grey.then_some(1),
    };
    written(convert(r).expect("encode the test JPEG"))
}

/// Rebuild `jpeg` into 16-bit PNG bytes, with the report.
fn rebuild(jpeg: &[u8], step: EnhanceStep, threads: u32) -> (ConvertGraphReport, Image) {
    let mut r = request(Source::Bytes(jpeg.to_vec()), InputFormat::Jpeg, png16());
    r.pixel = PixelSpec {
        depth: Some(Depth::Sixteen),
        channels: None,
    };
    // A JPEG made here by TurboJPEG carries no profile.
    if !jpeg.windows(11).any(|w| w == b"ICC_PROFILE") {
        r.color = ColorPolicy::Assign {
            to: ColorSpaceRef::Srgb,
        };
    }
    r.enhance = Some(vec![step]);
    r.threads = threads;
    let report = convert(r).expect("reconstruct");
    let img = decode(written_bytes(&report), InputFormat::Png);
    (report, img)
}

fn samples16(img: &Image) -> Vec<f64> {
    match img.depth {
        Depth::Sixteen => img
            .data
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| u16::from_ne_bytes([c[0], c[1]]) as f64)
            .collect(),
        Depth::Eight => img.data.iter().map(|&v| v as f64 * 257.0).collect(),
        Depth::F32 => panic!("a reconstruction test never writes f32"),
    }
}

fn psnr(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    let mse = a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum::<f64>() / a.len() as f64;
    10.0 * (65535.0f64 * 65535.0 / mse).log10()
}

fn rms(a: &[f64], b: &[f64]) -> f64 {
    let mse = a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum::<f64>() / a.len() as f64;
    mse.sqrt()
}

/// Mean absolute step across 8-pixel block boundaries over the mean step
/// inside blocks, on the first channel: 1 for an image with no block
/// structure, above 1 for a blocky one.
fn blockiness(img: &[f64], w: usize, h: usize, ch: usize) -> f64 {
    let (mut edge, mut ne, mut inner, mut ni) = (0f64, 0u64, 0f64, 0u64);
    for y in 0..h {
        for x in 0..w - 1 {
            let d = (img[(y * w + x + 1) * ch] - img[(y * w + x) * ch]).abs();
            if x % 8 == 7 {
                edge += d;
                ne += 1;
            } else {
                inner += d;
                ni += 1;
            }
        }
    }
    (edge / ne as f64) / (inner / ni as f64)
}

/// Per-sample comparison of a 16-bit rebuild with libjpeg-turbo's 8-bit
/// decode: the largest difference and the fraction within one code value.
/// libjpeg clips each plane to `0..=255` before its colour conversion and
/// PIXL does not, so a pixel whose luma it clipped is not compared.
fn against_libjpeg(rebuilt: &Image, jpeg: &[u8]) -> (u32, f64) {
    let reference = decode(jpeg, InputFormat::Jpeg);
    assert_eq!(
        (rebuilt.width, rebuilt.height, rebuilt.channels),
        (reference.width, reference.height, reference.channels)
    );
    let ch = rebuilt.channels as usize;
    let planes = turbojpeg::decompress_to_yuv(jpeg).unwrap();
    // Rows padded to four bytes.
    let rows = planes
        .pixels
        .chunks_exact((rebuilt.width as usize).next_multiple_of(4));
    let luma: Vec<u8> = rows
        .take(rebuilt.height as usize)
        .flat_map(|row| &row[..rebuilt.width as usize])
        .copied()
        .collect();
    let ours = samples16(rebuilt);
    let (mut max, mut within, mut compared) = (0u32, 0usize, 0usize);
    let pixels = ours.chunks_exact(ch).zip(reference.data.chunks_exact(ch));
    for ((o, r), &y) in pixels.zip(&luma) {
        if matches!(y, 0 | 255) {
            continue;
        }
        for (o, &r) in o.iter().zip(r) {
            let d = ((o / 257.0).round() as i32 - r as i32).unsigned_abs();
            max = max.max(d);
            within += usize::from(d <= 1);
            compared += 1;
        }
    }
    assert!(
        compared * 10 > ours.len() * 9,
        "{compared} of {} samples compared",
        ours.len()
    );
    (max, within as f64 / compared as f64)
}

/// The fields of `JpegReconstructReport` this file checks, from the node's
/// detail line.
struct JpegInfo {
    colour: String,
    sampling: String,
    progressive: bool,
    iterations: u32,
    solve_ms: u64,
    coefficients: u64,
    requantised_mismatches: u64,
}

fn detail_field<'a>(detail: &'a str, name: &str) -> &'a str {
    let key = format!("{name}: ");
    let start = detail
        .find(&key)
        .unwrap_or_else(|| panic!("no `{name}` in {detail}"))
        + key.len();
    let rest = &detail[start..];
    let end = rest.find(", ").unwrap_or(rest.len());
    rest[..end].trim()
}

fn report_of(r: &ConvertGraphReport) -> JpegInfo {
    let node = r
        .render
        .nodes
        .iter()
        .find(|n| n.kind == "JpegReconstruct")
        .unwrap_or_else(|| panic!("no JpegReconstruct node in {:?}", r.render.nodes));
    let detail = node.detail.as_deref().expect("JpegReconstruct reports");
    JpegInfo {
        colour: detail_field(detail, "colour").trim_matches('"').to_string(),
        sampling: detail_field(detail, "sampling")
            .trim_matches('"')
            .to_string(),
        progressive: detail_field(detail, "progressive") == "true",
        iterations: detail_field(detail, "iterations").parse().unwrap(),
        solve_ms: detail_field(detail, "solve_ms").parse().unwrap(),
        coefficients: detail_field(detail, "coefficients").parse().unwrap(),
        requantised_mismatches: detail_field(detail, "requantised_mismatches")
            .parse()
            .unwrap(),
    }
}

fn node_count(r: &ConvertGraphReport, kind: &str) -> usize {
    r.render.nodes.iter().filter(|n| n.kind == kind).count()
}

#[test]
fn iterations_zero_is_the_exact_float_decode_of_every_layout() {
    let truth = truth_png();
    let cases = [
        ("4:4:4", Subsampling::None, false, None),
        (
            "4:2:2",
            Subsampling::Half,
            false,
            Some(ChromaUpsample::Triangle),
        ),
        (
            "4:2:0",
            Subsampling::Quarter,
            false,
            Some(ChromaUpsample::Triangle),
        ),
        ("grey", Subsampling::Grey, true, None),
    ];
    for (name, sub, grey, chroma) in cases {
        let jpeg = make_jpeg(truth, 85, sub, grey);
        let (report, img) = rebuild(&jpeg, step(0, 0.0, 500.0, chroma), 4);
        let j = report_of(&report);
        assert_eq!(j.sampling, name);
        assert_eq!(j.requantised_mismatches, 0, "{name}");
        assert!(j.coefficients > 0);
        assert_eq!(j.iterations, 0, "the exact decode estimates nothing");
        assert_eq!(node_count(&report, "EncodeFile"), 1);
        assert_eq!(img.depth, Depth::Sixteen);
        let (max, within) = against_libjpeg(&img, &jpeg);
        eprintln!("{name}: max {max}, within one {within:.6}");
        // libjpeg's integer IDCT is itself up to one code value off the
        // exact transform (IEEE 1180), and its colour conversion multiplies a
        // chroma error by up to 1.772 and rounds again: grey can differ by
        // one, colour by two, and subsampled colour — where libjpeg also
        // rounds its upsampling — by three. The planes themselves are held to
        // ±1 in the unit tests.
        let (bound, share) = match name {
            "grey" => (1, 1.0),
            "4:4:4" => (2, 0.99),
            _ => (3, 0.98),
        };
        assert!(
            max <= bound && within >= share,
            "{name}: max {max}, within one {within}"
        );
    }
}

#[test]
fn the_camera_file_rebuilds_with_its_own_colour_description() {
    let source = std::fs::read(fixture(JPEG)).unwrap();
    let mut r = request(Source::Bytes(source.clone()), InputFormat::Jpeg, png16());
    r.pixel = PixelSpec {
        depth: Some(Depth::Sixteen),
        channels: None,
    };
    r.metadata = MetadataPolicy::preserve_all();
    r.enhance = Some(vec![step(0, 0.0, 500.0, Some(ChromaUpsample::Triangle))]);
    let report = convert(r).unwrap();
    let j = report_of(&report);
    assert_eq!(
        (j.colour.as_str(), j.sampling.as_str(), j.progressive),
        ("YCbCr", "4:2:0", false)
    );
    assert_eq!(j.requantised_mismatches, 0);
    let out_meta = meta_of(InputFormat::Png, written_bytes(&report));
    assert!(out_meta.icc.is_some(), "the P3 profile travels");
    let kinds: Vec<&str> = report.render.nodes.iter().map(|n| n.kind).collect();
    assert!(
        kinds
            .iter()
            .all(|k| matches!(*k, "JpegReconstruct" | "SourceMetadata" | "EncodeFile")),
        "Preserve moves nothing: {kinds:?}"
    );
    let out = written_bytes(&report).to_vec();
    let built = decode(&out, InputFormat::Png);
    let src_meta = meta_of(InputFormat::Jpeg, &source);
    assert_eq!(out_meta.icc, src_meta.icc, "the ICC is carried verbatim");
    let (max, within) = against_libjpeg(&built, &source);
    eprintln!("camera 4:2:0: max {max}, within one {within:.6}");
    assert!(max <= 3 && within >= 0.98, "max {max}, within one {within}");
}

#[test]
fn a_progressive_copy_rebuilds_bit_identically() {
    let jpeg = make_jpeg(truth_png(), 60, Subsampling::Quarter, false);
    let mut t = turbojpeg::Transform::op(turbojpeg::TransformOp::None);
    t.progressive = true;
    let progressive = turbojpeg::transform(&t, &jpeg).unwrap().to_vec();
    assert_ne!(progressive, jpeg);
    let s = step(8, 0.5, 500.0, Some(ChromaUpsample::Triangle));
    let (a, img_a) = rebuild(&jpeg, s.clone(), 4);
    let (b, img_b) = rebuild(&progressive, s, 4);
    assert!(!report_of(&a).progressive && report_of(&b).progressive);
    assert_eq!(
        img_a.data, img_b.data,
        "the same coefficients, the same image"
    );
}

#[test]
fn the_reconstruction_re_quantises_to_the_file_and_beats_the_plain_decode() {
    let truth_bytes = truth_png();
    let truth = decode(truth_bytes, InputFormat::Png);
    let truth16 = samples16(&truth);
    let (w, h) = (truth.width as usize, truth.height as usize);
    let jpeg = make_jpeg(truth_bytes, 40, Subsampling::Quarter, false);
    let plain = samples16(&decode(&jpeg, InputFormat::Jpeg));
    let (report, rebuilt) = rebuild(
        &jpeg,
        step(40, 0.5, 500.0, Some(ChromaUpsample::Triangle)),
        8,
    );
    let j = report_of(&report);
    assert_eq!(
        j.requantised_mismatches, 0,
        "every coefficient re-quantises to the file's"
    );
    assert!(
        j.iterations > 0,
        "the reconstruction estimates what the file leaves open"
    );
    let ours = samples16(&rebuilt);
    let (p_plain, p_ours) = (psnr(&plain, &truth16), psnr(&ours, &truth16));
    let (b_plain, b_ours) = (blockiness(&plain, w, h, 3), blockiness(&ours, w, h, 3));
    eprintln!(
        "q40 4:2:0: PSNR plain {p_plain:.3} dB, rebuilt {p_ours:.3} dB; blockiness plain {b_plain:.3}, rebuilt {b_ours:.3}; solve {} ms",
        j.solve_ms
    );
    assert!(p_ours >= p_plain + 0.3, "{p_ours} vs {p_plain}");
    assert!(
        b_ours - 1.0 <= 0.7 * (b_plain - 1.0),
        "blockiness above 1 drops by 30%: {b_ours} vs {b_plain}"
    );
}

/// A shallow 16-bit ramp, 0.30 → 0.36 across 768 pixels, as PNG bytes.
fn ramp_png() -> Vec<u8> {
    let (w, h) = (768usize, 64usize);
    let mut data = Vec::with_capacity(w * h * 6);
    for _ in 0..h {
        for x in 0..w {
            let v = ((0.30 + 0.06 * x as f64 / (w - 1) as f64) * 65535.0).round() as u16;
            for _ in 0..3 {
                data.extend_from_slice(&v.to_ne_bytes());
            }
        }
    }
    let img = Image {
        width: w as u32,
        height: h as u32,
        channels: 3,
        depth: Depth::Sixteen,
        data,
        meta: Default::default(),
    };
    encode_png_tagged(&img)
}

/// Banding as a number: the sum of squared steps between neighbouring
/// columns of the row-averaged first channel, in 8-bit code values. Total
/// variation is the same for every monotone profile; this is not — a
/// staircase of two-code steps scores far above a ramp of the same rise.
fn quadratic_variation(img: &[f64], w: usize, h: usize, ch: usize) -> f64 {
    let column = |x: usize| (0..h).map(|y| img[(y * w + x) * ch]).sum::<f64>() / h as f64 / 257.0;
    (1..w).map(|x| (column(x) - column(x - 1)).powi(2)).sum()
}

#[test]
fn a_banded_gradient_comes_back_as_a_ramp() {
    let truth_bytes = ramp_png();
    let truth = samples16(&decode(&truth_bytes, InputFormat::Png));
    // At q50 the luma DC step is 16, so block means come in steps of two
    // code values: the plain decode is a staircase, and a ramp is among the
    // images the file allows.
    let jpeg = make_jpeg(&truth_bytes, 50, Subsampling::None, false);
    let plain = samples16(&decode(&jpeg, InputFormat::Jpeg));
    let (r0, first_order) = rebuild(&jpeg, step(200, 0.0, 0.0, None), 4);
    let (r1, second) = rebuild(&jpeg, step(200, 0.5, 500.0, None), 4);
    assert_eq!(report_of(&r0).requantised_mismatches, 0);
    assert_eq!(report_of(&r1).requantised_mismatches, 0);
    let (first_order, second) = (samples16(&first_order), samples16(&second));
    let qv = |v: &[f64]| quadratic_variation(v, 768, 64, 3);
    let (q_truth, q_plain, q_first, q_second) =
        (qv(&truth), qv(&plain), qv(&first_order), qv(&second));
    eprintln!(
        "ramp: quadratic variation truth {q_truth:.3}, plain {q_plain:.3}, smoothest {q_first:.3}, 0.5/500 {q_second:.3}; RMS plain {:.1}, smoothest {:.1}, 0.5/500 {:.1}",
        rms(&plain, &truth),
        rms(&first_order, &truth),
        rms(&second, &truth)
    );
    // The staircase goes, and with the settings the texture tests use.
    assert!(q_first <= 0.1 * q_plain, "{q_first} vs {q_plain}");
    assert!(q_second <= 0.05 * q_plain, "{q_second} vs {q_plain}");
    assert!(rms(&second, &truth) <= 0.75 * rms(&plain, &truth));
}

/// A red field meeting a blue one on an odd column, as 8-bit PNG bytes.
fn edge_png() -> Vec<u8> {
    let (w, h) = (257usize, 64usize);
    let mut data = Vec::with_capacity(w * h * 3);
    for _ in 0..h {
        for x in 0..w {
            data.extend_from_slice(if x < 129 {
                &[200, 30, 40]
            } else {
                &[20, 40, 210]
            });
        }
    }
    let img = Image {
        width: w as u32,
        height: h as u32,
        channels: 3,
        depth: Depth::Eight,
        data,
        meta: Default::default(),
    };
    encode_png_tagged(&img)
}

#[test]
fn luma_guided_chroma_follows_the_luminance_edge() {
    let truth_bytes = edge_png();
    let truth = samples16(&decode(&truth_bytes, InputFormat::Png));
    let jpeg = make_jpeg(&truth_bytes, 95, Subsampling::Quarter, false);
    let (_, tri) = rebuild(
        &jpeg,
        step(0, 0.0, 500.0, Some(ChromaUpsample::Triangle)),
        4,
    );
    let (_, guided) = rebuild(
        &jpeg,
        step(
            0,
            0.0,
            500.0,
            Some(ChromaUpsample::LumaGuided {
                radius: 2,
                epsilon: 1e-4,
            }),
        ),
        4,
    );
    // Error in the eight columns either side of the edge.
    let near_edge = |img: &[f64]| {
        let w = 257usize;
        let mut e = 0f64;
        let mut n = 0usize;
        for y in 0..64 {
            for x in 121..137 {
                for c in 0..3 {
                    let i = (y * w + x) * 3 + c;
                    e += (img[i] - truth[i]).abs();
                    n += 1;
                }
            }
        }
        e / n as f64
    };
    let (e_tri, e_guided) = (near_edge(&samples16(&tri)), near_edge(&samples16(&guided)));
    eprintln!("edge error: triangle {e_tri:.1}, luma-guided {e_guided:.1}");
    assert!(e_guided < 0.75 * e_tri, "{e_guided} vs {e_tri}");
}

#[test]
fn threads_never_change_a_sample() {
    let jpeg = make_jpeg(truth_png(), 40, Subsampling::Quarter, false);
    for s in [
        step(0, 0.0, 500.0, Some(ChromaUpsample::Triangle)),
        step(
            20,
            0.5,
            500.0,
            Some(ChromaUpsample::LumaGuided {
                radius: 3,
                epsilon: 1e-3,
            }),
        ),
    ] {
        let (_, one) = rebuild(&jpeg, s.clone(), 1);
        let (_, seven) = rebuild(&jpeg, s, 7);
        assert_eq!(one.data, seven.data);
    }
}

#[test]
fn the_rebuilt_frame_composes_with_orientation_grade_crop_and_resize() {
    let jpeg = make_jpeg(truth_png(), 70, Subsampling::Quarter, false);
    let s = step(4, 0.5, 500.0, Some(ChromaUpsample::Triangle));
    let (_, upright) = rebuild(&jpeg, s.clone(), 4);

    // Orientation: exactly the upright rebuild, turned.
    let mut r = request(Source::Bytes(jpeg.clone()), InputFormat::Jpeg, png16());
    r.pixel = PixelSpec {
        depth: Some(Depth::Sixteen),
        channels: None,
    };
    r.enhance = Some(vec![s.clone()]);
    r.framing = Some(Framing {
        orientation: Orientation::Rotate90,
        rotate_degrees: 0.0,
        rotate_resampler: Resampler::Bilinear,
        transform: None,
        outside: None,
        crop: None,
    });
    let report = convert(r.clone()).unwrap();
    let turned = decode(written_bytes(&report), InputFormat::Png);
    assert_eq!(
        (turned.width, turned.height),
        (upright.height, upright.width)
    );
    let (w, h) = (upright.width as usize, upright.height as usize);
    let px = 6;
    for dy in 0..turned.height as usize {
        for dx in 0..turned.width as usize {
            // Rotate90 (EXIF 6): output (dx, dy) comes from source (dy, h − 1 − dx).
            let (sx, sy) = (dy, h - 1 - dx);
            let a = &turned.data[(dy * h + dx) * px..][..px];
            let b = &upright.data[(sy * w + sx) * px..][..px];
            assert_eq!(a, b, "({dx}, {dy})");
        }
    }

    // A grade, a crop and a resize after it, rounded once.
    r.framing = Some(Framing {
        orientation: Orientation::Normal,
        rotate_degrees: 0.0,
        rotate_resampler: Resampler::Bilinear,
        transform: None,
        outside: None,
        crop: Some(CropRect {
            x: 0.25,
            y: 0.25,
            width: 0.5,
            height: 0.5,
        }),
    });
    r.grade = Some(Grade {
        layers: vec![GradeLayer {
            name: "base".into(),
            enabled: true,
            opacity: 1.0,
            mask: None,
            blend: Blend::NORMAL,
            stages: vec![GradeStage {
                space: GradeSpace::LinearWorking,
                ops: vec![GradeOp::Primary(Primary {
                    exposure: 0.5,
                    ..Primary::IDENTITY
                })],
            }],
        }],
    });
    r.resize = Resize::Exact {
        width: w as u32 / 4,
        height: h as u32 / 4,
    };
    r.dither = Dither::TriangularNoise { seed: 7 };
    let report = convert(r).unwrap();
    let (ow, oh, _) = output_dims(&report);
    assert_eq!((ow, oh), (w as u32 / 4, h as u32 / 4));
    assert!(node_count(&report, "GradeOps") > 0);
    assert_eq!(node_count(&report, "EncodeFile"), 1);
}

#[test]
fn every_refusal_names_its_field() {
    let jpeg = make_jpeg(truth_png(), 70, Subsampling::Quarter, false);
    let jpeg444 = make_jpeg(truth_png(), 70, Subsampling::None, false);
    let base = |bytes: &[u8], steps: Vec<EnhanceStep>| {
        let mut r = request(Source::Bytes(bytes.to_vec()), InputFormat::Jpeg, png16());
        r.enhance = Some(steps);
        r
    };
    let tri = Some(ChromaUpsample::Triangle);
    let field_of = |r: ConvertRequest| match convert(r) {
        Err(PixlError::InvalidRequest { field, .. }) => field,
        Err(PixlError::Unsupported { operation, .. }) => format!("unsupported: {operation}"),
        other => panic!("expected a refusal, got {other:?}"),
    };

    assert_eq!(field_of(base(&jpeg, vec![])), "enhance");
    // The file's gain map is held to the request as a decode holds it: the
    // coefficients rebuild the base alone.
    let mapped = std::fs::read(fixture("ultrahdr_test.jpg")).unwrap();
    let rebuilt = || base(&mapped, vec![step(0, 0.0, 500.0, tri)]);
    assert_eq!(field_of(rebuilt()), "gain_map");
    let mut master = rebuilt();
    master.pixel.depth = Some(Depth::Sixteen);
    master.metadata = MetadataPolicy::preserve_all();
    master.color = ColorPolicy::Master {
        headroom: true,
        peak: MasterPeak::Measured,
        ceiling: Some(Ceiling::Peak),
        reach: MasterReach::Measured,
        look: RawLook::Colorimetric,
        float: MasterFloat::LinearPixlRgb,
        companion: None,
    };
    assert_eq!(field_of(master), "enhance[0]");
    let mut no_map = base(&jpeg, vec![step(0, 0.0, 500.0, tri)]);
    no_map.gain_map = Some(GainMapMode::Base);
    assert_eq!(field_of(no_map), "gain_map");
    assert_eq!(
        field_of(base(
            &jpeg,
            vec![step(0, 0.0, 500.0, tri), step(0, 0.0, 500.0, tri)]
        )),
        "enhance[1]"
    );
    let mut png_input = base(truth_png(), vec![step(0, 0.0, 500.0, None)]);
    png_input.input = InputFormat::Png;
    assert_eq!(field_of(png_input), "enhance[0]");
    assert_eq!(
        field_of(base(&jpeg, vec![step(1001, 0.0, 500.0, tri)])),
        "enhance[0].iterations"
    );
    for bad in [-1.0, f32::NAN, f32::INFINITY] {
        assert_eq!(
            field_of(base(&jpeg, vec![step(1, bad, 500.0, tri)])),
            "enhance[0].second_order"
        );
    }
    assert_eq!(
        field_of(base(&jpeg, vec![step(1, 0.5, -1.0, tri)])),
        "enhance[0].fidelity"
    );
    let missing_chroma = field_of(base(&jpeg, vec![step(0, 0.0, 500.0, None)]));
    assert!(
        missing_chroma.starts_with("nodes[") && missing_chroma.ends_with(".step.chroma"),
        "4:2:0 needs its chroma named: {missing_chroma}"
    );
    let extra_chroma = field_of(base(&jpeg444, vec![step(0, 0.0, 500.0, tri)]));
    assert!(
        extra_chroma.starts_with("nodes[") && extra_chroma.ends_with(".step.chroma"),
        "4:4:4 has nothing to upsample: {extra_chroma}"
    );
    assert_eq!(
        field_of(base(
            &jpeg,
            vec![step(
                0,
                0.0,
                500.0,
                Some(ChromaUpsample::LumaGuided {
                    radius: 0,
                    epsilon: 1e-3
                })
            )]
        )),
        "enhance[0].chroma.radius"
    );
    assert_eq!(
        field_of(base(
            &jpeg,
            vec![step(
                0,
                0.0,
                500.0,
                Some(ChromaUpsample::LumaGuided {
                    radius: 2,
                    epsilon: 0.0
                })
            )]
        )),
        "enhance[0].chroma.epsilon"
    );
    // The graph clips a render ROI to the frame instead of refusing an
    // out-of-frame region; the old `region` refusal is gone with the old
    // executor.
    let mut ai = base(&jpeg, vec![step(0, 0.0, 500.0, tri)]);
    ai.resampler = Resampler::Ai;
    ai.resize = Resize::Scale { factor: 2.0 };
    // A well-formed reference, so a build with the model path reaches the
    // pairing rather than the missing model. Nothing is loaded.
    ai.upscaler = Some(UpscalerRef {
        model: ModelRef::Onnx(OnnxModel {
            model_path: "/nonexistent/model.onnx".into(),
            runtime_library: "/nonexistent/libonnxruntime.so".into(),
            provider: ExecutionProvider::Cpu,
            session: SessionSpec {
                threads: 1,
                optimisation: GraphOptimisation::All,
                deterministic: true,
                intra_op_spinning: false,
                cpu_arena: true,
                dimensions: Vec::new(),
            },
        }),
        model_space: ModelSpace::Srgb,
        input: TensorSpec::nchw_rgb_unit("input"),
        output: TensorSpec::nchw_rgb_unit("output"),
        scale: 2,
        tiling: ModelInput::Dynamic {
            tile: 64,
            overlap: 8,
            multiple: 2,
        },
        then: None,
        alpha: AlphaUpscale::Resample(Resampler::Lanczos3),
    });
    match convert(ai) {
        Err(PixlError::Unsupported { operation, .. }) => {
            assert_eq!(operation, "enhance with the ai resampler")
        }
        // Without the `enhance` feature the model path is refused first.
        Err(PixlError::NotImplemented { feature }) => assert!(feature.contains("enhance")),
        other => panic!("{other:?}"),
    }
    let mut repack = base(&jpeg, vec![step(0, 0.0, 500.0, tri)]);
    repack.encode = Encode::JxlJpegRepack {
        effort: 7,
        threads: 1,
    };
    let repack_refusal = match transcode(repack) {
        Err(PixlError::InvalidRequest { field, .. }) => field,
        Err(PixlError::Unsupported { operation, .. }) => format!("unsupported: {operation}"),
        other => panic!("expected a refusal, got {other:?}"),
    };
    assert_eq!(
        repack_refusal,
        "unsupported: pixel work on a bitstream copy"
    );
    let mut five = base(&jpeg, vec![step(0, 0.0, 500.0, tri)]);
    five.pixel.channels = Some(5);
    assert_eq!(field_of(five), "pixel.channels");

    // A 12-bit frame header: the precision byte patched.
    let mut twelve = jpeg444.clone();
    let sof = twelve.windows(2).position(|w| w == [0xFF, 0xC0]).unwrap();
    twelve[sof + 4] = 12;
    assert_eq!(
        field_of(base(&twelve, vec![step(0, 0.0, 500.0, None)])),
        "unsupported: jpeg reconstruct"
    );
    // A CMYK (YCCK) JPEG.
    let cmyk = turbojpeg::compress(
        turbojpeg::Image {
            pixels: &vec![100u8; 64 * 64 * 4][..],
            width: 64,
            pitch: 64 * 4,
            height: 64,
            format: turbojpeg::PixelFormat::CMYK,
        },
        90,
        turbojpeg::Subsamp::None,
    )
    .unwrap()
    .to_vec();
    assert_eq!(
        field_of(base(&cmyk, vec![step(0, 0.0, 500.0, None)])),
        "unsupported: jpeg reconstruct"
    );
}

// ── Regions and channels ─────────────────────────────────────────────────────

/// The reconstruction is solved over the whole image — every iteration
/// carries values further — so a region runs it whole and cuts: the region
/// is the full render cut, byte for byte.
#[test]
fn a_region_of_a_reconstruction_is_the_full_render_cut() {
    let jpeg = make_jpeg(truth_png(), 50, Subsampling::Quarter, false);
    let rebuild_at = |region: Option<Region>| {
        let mut r = request(Source::Bytes(jpeg.clone()), InputFormat::Jpeg, png16());
        r.pixel = PixelSpec {
            depth: Some(Depth::Sixteen),
            channels: None,
        };
        r.enhance = Some(vec![step(20, 0.5, 500.0, Some(ChromaUpsample::Triangle))]);
        r.region = region;
        decode(
            written_bytes(&convert(r).expect("reconstruct")),
            InputFormat::Png,
        )
    };
    let full = rebuild_at(None);
    for (x, y, w, h) in [(0u32, 0u32, 200u32, 150u32), (700, 500, 300, 260)] {
        let part = rebuild_at(Some(Region {
            x,
            y,
            width: w,
            height: h,
            margin: 0,
        }));
        assert_eq!((part.width, part.height), (w, h));
        let px = 6;
        let mut cut = Vec::new();
        for row in y..y + h {
            let start = (row * full.width + x) as usize * px;
            cut.extend_from_slice(&full.data[start..start + w as usize * px]);
        }
        assert!(
            part.data == cut,
            "the region at {x},{y} is not the full render cut"
        );
    }
}

/// The reconstruction's float frame takes `pixel.channels` as an integer
/// image does: grey is the BT.709 luma of the encoded values, unrounded;
/// alpha is added opaque.
#[test]
fn a_reconstruction_changes_channels_unrounded() {
    let jpeg = make_jpeg(truth_png(), 75, Subsampling::Quarter, false);
    let floats = |channels: Option<u8>| {
        let mut r = request(
            Source::Bytes(jpeg.clone()),
            InputFormat::Jpeg,
            Encode::Pixels {
                sample: PixelSample::F32,
            },
        );
        r.metadata = MetadataPolicy::preserve_all();
        r.pixel = PixelSpec {
            depth: Some(Depth::F32),
            channels,
        };
        r.enhance = Some(vec![step(10, 0.5, 500.0, Some(ChromaUpsample::Triangle))]);
        let report = convert(r)?;
        let (_, _, channels) = output_dims(&report);
        let v: Vec<f32> = written_bytes(&report)
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        Ok::<_, PixlError>((v, channels))
    };
    let (rgb, ch) = floats(None).unwrap();
    assert_eq!(ch, 3);
    let (rgba, ch) = floats(Some(4)).unwrap();
    assert_eq!(ch, 4);
    for (a, p) in rgba.as_chunks::<4>().0.iter().zip(rgb.as_chunks::<3>().0) {
        assert_eq!((a[0], a[1], a[2], a[3]), (p[0], p[1], p[2], 1.0));
    }
    // The graph refuses changing the colour channel count (3 -> 1) by
    // pixel.channels; the old grey conversion is gone with the old executor.
    match floats(Some(1)) {
        Err(PixlError::InvalidRequest { field, .. }) => assert_eq!(field, "pixel.channels"),
        other => panic!("expected pixel.channels refusal, got {other:?}"),
    }
}

/// A 96 × 64 card through TurboJPEG's own compressor at quality 80, 4:4:4,
/// with `param` set: the file kinds `Encode::Jpeg` does not write.
fn turbo_jpeg(param: Option<(turbojpeg::raw::TJPARAM, turbojpeg::libc::c_int)>) -> Vec<u8> {
    use turbojpeg::libc::c_int;
    use turbojpeg::raw;

    let (w, h) = (96usize, 64usize);
    let pixels: Vec<u8> = (0..w * h)
        .flat_map(|i| {
            let (x, y) = (i % w, i / w);
            [(2 * x) as u8, (3 * y) as u8, ((x * y) % 256) as u8]
        })
        .collect();
    let mut jpeg = std::ptr::null_mut();
    let mut size: raw::size_t = 0;
    // SAFETY: the handle is checked and destroyed here; every parameter set is
    // a plain integer; `pixels` holds `h` rows of `w` RGB pixels at pitch 0
    // (packed); TurboJPEG allocates `jpeg`, `size` bytes, which are copied
    // and freed with `tj3Free`.
    unsafe {
        let handle = raw::tj3Init(raw::TJINIT_TJINIT_COMPRESS as c_int);
        assert!(!handle.is_null(), "tj3Init");
        let mut params = vec![
            (raw::TJPARAM_TJPARAM_QUALITY, 80),
            (raw::TJPARAM_TJPARAM_SUBSAMP, raw::TJSAMP_TJSAMP_444),
        ];
        params.extend(param);
        for (name, value) in params {
            assert_eq!(
                raw::tj3Set(handle, name as c_int, value),
                0,
                "tj3Set {name}"
            );
        }
        let status = raw::tj3Compress8(
            handle,
            pixels.as_ptr(),
            w as c_int,
            0,
            h as c_int,
            raw::TJPF_TJPF_RGB,
            &mut jpeg,
            &mut size,
        );
        assert_eq!(status, 0, "tj3Compress8");
        let out = std::slice::from_raw_parts(jpeg, size as usize).to_vec();
        raw::tj3Free(jpeg.cast());
        raw::tj3Destroy(handle);
        out
    }
}

#[test]
fn an_rgb_jpeg_rebuilds_without_a_colour_conversion() {
    let jpeg = turbo_jpeg(Some((
        turbojpeg::raw::TJPARAM_TJPARAM_COLORSPACE,
        turbojpeg::raw::TJCS_TJCS_RGB as turbojpeg::libc::c_int,
    )));
    let (report, img) = rebuild(&jpeg, step(0, 0.0, 500.0, None), 4);
    let j = report_of(&report);
    assert_eq!((j.colour.as_str(), j.sampling.as_str()), ("RGB", "4:4:4"));
    assert_eq!(j.requantised_mismatches, 0);
    // Each channel is its own inverse DCT, within a code of libjpeg's
    // integer one (IEEE 1180), as grey is.
    let (max, _) = against_libjpeg(&img, &jpeg);
    assert!(max <= 1, "max {max}");
}

#[test]
fn an_arithmetic_coded_jpeg_rebuilds_as_its_huffman_twin() {
    let huffman = turbo_jpeg(None);
    let arithmetic = turbo_jpeg(Some((turbojpeg::raw::TJPARAM_TJPARAM_ARITHMETIC, 1)));
    // SOF9: extended sequential, arithmetic coding.
    assert!(arithmetic.windows(2).any(|w| w == [0xFF, 0xC9]));
    let s = step(8, 0.5, 500.0, None);
    let (a, img_a) = rebuild(&huffman, s.clone(), 4);
    let (b, img_b) = rebuild(&arithmetic, s, 4);
    assert_eq!(report_of(&a).requantised_mismatches, 0);
    assert_eq!(report_of(&b).requantised_mismatches, 0);
    assert_eq!(
        img_a.data, img_b.data,
        "the same coefficients, the same image"
    );
}
