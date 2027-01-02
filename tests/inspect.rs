//! Inspecting a mask: `ConvertRequest::inspect` outputs the coverage plane the
//! grade used instead of the picture, so a host can overlay what a mask
//! selects. Since 0.21.0 also a qualifier's key (E77), under any colour
//! policy (E39), beside the picture from the same render (E38), and soft
//! proofing's gamut warning (E22).
//!
//! The assertions are about where the plane comes from — evaluated where the
//! grade evaluates it, on the layer's input or the group's — and about it
//! being framed like the picture would have been. A rectangle on pixel
//! boundaries is exact in the rasteriser, so its plane is compared value for
//! value with the rectangle itself.

use pixl_engine::graph::lower::convert::{ConvertGraphReport, Written, graph_from_convert_request};
use pixl_engine::graph::*;
use pixl_engine::*;
use std::collections::HashMap;
use std::io::Cursor;
use std::path::PathBuf;
use std::sync::{Arc, OnceLock};

const PNG_RGB: &str = "sfsfs.png"; // 3084x1344 RGBA 8-bit (opaque), assumed sRGB
const W: u32 = 3084;
const H: u32 = 1344;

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

/// An inspection of `grade` into a PNG, with everything else as an
/// inspection needs it.
fn request(sink: &str, grade: Grade, inspect: Inspect) -> ConvertRequest {
    ConvertRequest {
        source: Source::Path(fixture(PNG_RGB)),
        sink: Sink::Path(sink.to_string()),
        input: InputFormat::Png,
        resize: Resize::None,
        resampler: Resampler::Lanczos3,
        pixel: PixelSpec::keep(),
        encode: png_encode(),
        metadata: MetadataPolicy::strip_all(),
        colour: ColourPolicy::Preserve,
        raw: None,
        upscaler: None,
        grade: Some(grade),
        dither: Dither::None,
        hdr: None,
        threads: 4,
        limits: None,
        framing: None,
        region: None,
        inspect: Some(inspect),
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

fn written_bytes(report: &ConvertGraphReport) -> Vec<u8> {
    match &report.written {
        Written::Bytes(bytes) => bytes.clone(),
        Written::File { path, .. } => std::fs::read(path).unwrap(),
    }
}

fn decode_png_bytes(bytes: &[u8]) -> Image {
    let mut dec = png::Decoder::new(Cursor::new(bytes));
    dec.set_transformations(png::Transformations::EXPAND);
    let mut reader = dec.read_info().unwrap();
    let size = reader.output_buffer_size().unwrap();
    let mut buf = vec![0u8; size];
    let frame = reader.next_frame(&mut buf).unwrap();
    buf.truncate(frame.buffer_size());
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
        channels: frame.color_type.samples() as u8,
        depth,
        data: buf,
        meta: Meta::default(),
    }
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

fn encode_png_bytes(img: &Image) -> Vec<u8> {
    let mut out = Vec::new();
    {
        let mut enc = png::Encoder::new(&mut out, img.width, img.height);
        enc.set_color(match img.channels {
            1 => png::ColorType::Grayscale,
            2 => png::ColorType::GrayscaleAlpha,
            3 => png::ColorType::Rgb,
            4 => png::ColorType::Rgba,
            n => panic!("unsupported PNG channels {n}"),
        });
        enc.set_depth(png::BitDepth::Eight);
        let mut writer = enc.write_header().unwrap();
        writer.write_image_data(&img.data).unwrap();
    }
    if let Some(cicp) = img.meta.cicp {
        let tail = out.split_off(8 + 25);
        out.extend_from_slice(&png_chunk(
            b"cICP",
            &[
                cicp.primaries,
                cicp.transfer,
                cicp.matrix,
                u8::from(cicp.full_range),
            ],
        ));
        out.extend_from_slice(&tail);
    }
    out
}

fn decode_engine(input: InputFormat, bytes: &[u8]) -> Image {
    use pixl_engine::graph::nodes::pipeline::decode_file::DecodeFile;
    use pixl_engine::graph::nodes::pipeline::encode_file::{
        EncodeFile, OutputSignal, SdrSignal, SdrSpace,
    };
    use pixl_engine::graph::nodes::pipeline::source_metadata::SourceMetadata;
    use pixl_engine::graph::nodes::pipeline::{DecodeScale, FileSource, SourceColour};
    let info = probe(Source::Bytes(bytes.to_vec())).unwrap();
    let colour = if info.has_icc || info.has_cicp {
        SourceColour::Embedded
    } else {
        SourceColour::Stated {
            space: ColourSpaceRef::Srgb,
        }
    };
    let sample = match info.depth {
        Depth::Eight => PixelSample::U8,
        Depth::Sixteen => PixelSample::U16,
        Depth::F32 => PixelSample::F32,
    };
    let (meta_uid, decode_uid, enc_uid) = (Uid(1), Uid(2), Uid(3));
    let graph = Graph {
        nodes: vec![
            Node {
                uid: meta_uid,
                name: "meta".into(),
                kind: NodeKind::SourceMetadata(SourceMetadata {
                    source: FileSource::Key("src".into()),
                    input,
                })
                .into(),
                curves: Vec::new(),
                inputs: Vec::new(),
            },
            Node {
                uid: decode_uid,
                name: "decode".into(),
                kind: NodeKind::DecodeFile(DecodeFile {
                    source: FileSource::Key("src".into()),
                    input,
                    colour,
                    gain_map: None,
                    scale: DecodeScale::Full,
                })
                .into(),
                curves: Vec::new(),
                inputs: Vec::new(),
            },
            Node {
                uid: enc_uid,
                name: "encode".into(),
                kind: NodeKind::EncodeFile(EncodeFile {
                    direct: None,
                    encode: Encode::Pixels { sample },
                    signal: OutputSignal::Sdr(SdrSignal {
                        space: SdrSpace::Srgb,
                        intent: RenderingIntent::RelativeColorimetric,
                        black_point_compensation: false,
                        gamut: GamutMap::Clip,
                    }),
                    depth: info.depth,
                    dither: Dither::None,
                    alpha: matches!(info.channels, 2 | 4),
                    metadata: MetadataPolicy::preserve_all(),
                    reset_exif_orientation: false,
                })
                .into(),
                curves: Vec::new(),
                inputs: vec![
                    Input {
                        port: "image".into(),
                        from: decode_uid,
                    },
                    Input {
                        port: "metadata".into(),
                        from: meta_uid,
                    },
                ],
            },
        ],
        outputs: vec![Output {
            name: "file".into(),
            from: enc_uid,
        }],
    };
    let mut files = HashMap::new();
    files.insert("src".to_string(), Arc::new(bytes.to_vec()));
    let report = render(RenderRequest {
        graph: graph.into(),
        outputs: vec!["file".into()],
        at: Time::ZERO,
        span: RenderSpan::Instant,
        roi: None,
        scale: Rational { num: 1, den: 1 },
        placement: pixl_engine::graph::Placement::Cpu,
        threads: pixl_engine::Threads::Scoped(1),
        limits: None,
        cancel: None,
        cache: None,
        resources: Resources {
            stills: HashMap::new(),
            plugins: HashMap::new(),
            frame_sources: HashMap::new(),
            audio_sources: HashMap::new(),
            files,
            model_sessions: Vec::new(),
            fonts: HashMap::new(),
            gpu_frames: HashMap::new(),
            meshes: HashMap::new(),
            pixels: HashMap::new(),
        },
    })
    .unwrap();
    let data = match &report.outputs[0].1 {
        Value::Encoded(b) => b.as_ref().clone(),
        other => panic!("no encoded pixels: {other:?}"),
    };
    Image {
        width: info.width,
        height: info.height,
        channels: info.channels,
        depth: info.depth,
        data,
        meta: Meta::default(),
    }
}

fn inspect_plane_value(report: &ConvertGraphReport) -> &PlaneValue {
    match report
        .render
        .outputs
        .iter()
        .find(|(n, _)| n == "inspect")
        .map(|(_, v)| v)
    {
        Some(Value::Plane(p)) => p,
        other => panic!("no inspect plane: {other:?}"),
    }
}

fn plane_to_image8(p: &PlaneValue) -> Image {
    Image {
        width: p.rect.width,
        height: p.rect.height,
        channels: 1,
        depth: Depth::Eight,
        data: p
            .data
            .iter()
            .map(|v| (v.clamp(0.0, 1.0) * 255.0).round() as u8)
            .collect(),
        meta: Meta::default(),
    }
}

fn plane_to_f32_image(p: &PlaneValue) -> Image {
    Image {
        width: p.rect.width,
        height: p.rect.height,
        channels: 1,
        depth: Depth::F32,
        data: p.data.iter().flat_map(|v| v.to_ne_bytes()).collect(),
        meta: Meta::default(),
    }
}

fn inspect_rect(report: &ConvertGraphReport) -> (i64, i64, u32, u32) {
    let p = inspect_plane_value(report);
    (p.rect.x, p.rect.y, p.rect.width, p.rect.height)
}

fn has_kind(report: &ConvertGraphReport, kind: &str) -> bool {
    report.render.nodes.iter().any(|n| n.kind == kind)
}

/// Run an inspection whose sink is `scratch(name)` and read the plane back.
fn plane(name: &str, req: ConvertRequest) -> (Image, ConvertGraphReport) {
    let report = convert(req).unwrap_or_else(|e| panic!("{name}: {e:?}"));
    let p = inspect_plane_value(&report);
    (plane_to_image8(p), report)
}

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

fn shape_mask(p: Polygon) -> Mask {
    Mask {
        components: vec![MaskComponent {
            shape: MaskShape::Polygon(p),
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
    }
}

fn srgb() -> GradeSpace {
    GradeSpace::Encoded {
        space: ColourSpaceRef::Srgb,
        intent: RenderingIntent::RelativeColorimetric,
        black_point_compensation: false,
    }
}

fn layer(mask: Option<Mask>, ops: Vec<GradeOp>) -> GradeLayer {
    GradeLayer {
        name: String::new(),
        enabled: true,
        opacity: 1.0,
        mask,
        blend: Blend::NORMAL,
        stages: vec![GradeStage { space: srgb(), ops }],
    }
}

fn exposure(stops: f32) -> GradeOp {
    GradeOp::Primary(Primary {
        exposure: stops,
        ..Primary::IDENTITY
    })
}

fn hue_shift(degrees: f32) -> GradeOp {
    GradeOp::Primary(Primary {
        hue_shift: degrees,
        ..Primary::IDENTITY
    })
}

/// A rectangle whose edges fall on pixel boundaries of the 3084x1344 frame:
/// x 771..2313, y 336..1008.
fn quarter_rect() -> Polygon {
    rect(0.25, 0.25, 0.75, 0.75)
}

fn assert_plane_is_rect(img: &Image, x0: u32, y0: u32, x1: u32, y1: u32, full: u32, what: &str) {
    let values: Vec<u32> = match img.depth {
        Depth::Eight => img.data.iter().map(|&v| v as u32).collect(),
        Depth::Sixteen => img.as_u16().iter().map(|&v| v as u32).collect(),
        Depth::F32 => panic!("{what}: a coverage plane is never f32 here"),
    };
    for y in 0..img.height {
        for x in 0..img.width {
            let want = if (x0..x1).contains(&x) && (y0..y1).contains(&y) {
                full
            } else {
                0
            };
            let got = values[(y * img.width + x) as usize];
            assert_eq!(got, want, "{what}: ({x}, {y})");
        }
    }
}

fn mean(img: &Image) -> f64 {
    img.data.iter().map(|&v| v as f64).sum::<f64>() / img.data.len() as f64 / 255.0
}

// ── What the plane is ────────────────────────────────────────────────────────

#[test]
fn a_layer_masks_plane_is_its_coverage_exactly() {
    let grade = Grade {
        layers: vec![layer(Some(shape_mask(quarter_rect())), vec![exposure(1.0)])],
    };
    let name = "inspect_layer_rect.png";
    let (img, report) = plane(
        name,
        request(
            &scratch(name),
            grade.clone(),
            Inspect::LayerMask { layer: 0 },
        ),
    );
    assert_eq!((img.width, img.height, img.channels), (W, H, 1));
    assert_eq!(img.depth, Depth::Eight);
    assert_plane_is_rect(&img, 771, 336, 2313, 1008, 255, "8-bit");
    // The plane is a graph output (a Value::Plane), with no metadata; the
    // node report of the inspection's path is present.
    assert!(!has_kind(&report, "InspectPlane"));
    assert!(has_kind(&report, "MaskPolygon"));

    // At 16 bits, full coverage is full scale when the plane is written.
    let name = "inspect_layer_rect16.png";
    let req = ConvertRequest {
        pixel: PixelSpec {
            depth: Some(Depth::Sixteen),
            channels: None,
        },
        ..request(&scratch(name), grade, Inspect::LayerMask { layer: 0 })
    };
    let info = probe(req.source.clone()).unwrap();
    let mut lowered =
        graph_from_convert_request(&req, &info, Uid::derive(Uid(0), "convert")).unwrap();
    let inspect_uid = lowered
        .graph
        .outputs
        .iter()
        .find(|o| o.name == "inspect")
        .unwrap()
        .from;
    let plane_img = Uid(0x9001);
    let sink = Uid(0x9002);
    lowered.graph.nodes.push(Node {
        uid: plane_img,
        name: "plane image".into(),
        kind: NodeKind::PlaneImage(pixl_engine::graph::nodes::pipeline::plane_image::PlaneImage {})
            .into(),
        curves: Vec::new(),
        inputs: vec![Input {
            port: "plane".into(),
            from: inspect_uid,
        }],
    });
    lowered.graph.nodes.push(Node {
        uid: sink,
        name: "plane sink".into(),
        kind: NodeKind::EncodeFile(
            pixl_engine::graph::nodes::pipeline::encode_file::EncodeFile {
                direct: None,
                encode: Encode::Png {
                    compression: PngCompression::Fast,
                    filter: PngFilter::NoFilter,
                },
                signal: pixl_engine::graph::nodes::pipeline::encode_file::OutputSignal::Sdr(
                    pixl_engine::graph::nodes::pipeline::encode_file::SdrSignal {
                        space: pixl_engine::graph::nodes::pipeline::encode_file::SdrSpace::Srgb,
                        intent: RenderingIntent::RelativeColorimetric,
                        black_point_compensation: false,
                        gamut: GamutMap::Clip,
                    },
                ),
                depth: Depth::Sixteen,
                dither: Dither::None,
                alpha: false,
                metadata: MetadataPolicy::strip_all(),
                reset_exif_orientation: false,
            },
        )
        .into(),
        curves: Vec::new(),
        inputs: vec![Input {
            port: "image".into(),
            from: plane_img,
        }],
    });
    lowered.graph.outputs.retain(|o| o.name != "file");
    lowered.graph.outputs.push(Output {
        name: "file".into(),
        from: sink,
    });
    let report = render(RenderRequest {
        graph: lowered.graph.into(),
        outputs: vec!["file".into()],
        at: Time::ZERO,
        span: RenderSpan::Instant,
        roi: None,
        scale: Rational { num: 1, den: 1 },
        placement: pixl_engine::graph::Placement::Cpu,
        threads: pixl_engine::Threads::Scoped(4),
        limits: None,
        cancel: None,
        cache: None,
        resources: Resources {
            stills: lowered.stills,
            plugins: HashMap::new(),
            frame_sources: HashMap::new(),
            audio_sources: HashMap::new(),
            files: lowered.files,
            model_sessions: Vec::new(),
            fonts: HashMap::new(),
            gpu_frames: HashMap::new(),
            meshes: HashMap::new(),
            pixels: HashMap::new(),
        },
    })
    .unwrap();
    let bytes = match &report.outputs[0].1 {
        Value::Encoded(b) => b.as_ref().clone(),
        other => panic!("no plane file: {other:?}"),
    };
    let img = decode_png_bytes(&bytes);
    assert_eq!(img.depth, Depth::Sixteen);
    assert_plane_is_rect(&img, 771, 336, 2313, 1008, 65535, "16-bit");
}

/// A key on the source's blues, as the mask of a second layer behind one that
/// turns every hue by 150°: the second layer's mask reads what the first made,
/// so it finds little blue; with the first layer switched off it finds the
/// sky. And a layer's own hue shift does not move its own mask, which reads
/// the layer's input.
#[test]
fn a_masks_plane_is_evaluated_on_the_layers_input() {
    let blue = || Mask {
        components: vec![MaskComponent {
            shape: MaskShape::Range(HslKey {
                hue: Some(KeyBand {
                    centre: 220.0,
                    width: 80.0,
                    softness: 30.0,
                }),
                saturation: None,
                luma: None,
                blur_radius: 0,
                invert: false,
            }),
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
        space: Some(srgb()),
    };
    let two_layers = |first_enabled: bool| Grade {
        layers: vec![
            GradeLayer {
                enabled: first_enabled,
                ..layer(None, vec![hue_shift(150.0)])
            },
            layer(Some(blue()), vec![exposure(0.5)]),
        ],
    };

    let name = "inspect_key_after_shift.png";
    let (after_shift, report) = plane(
        name,
        request(
            &scratch(name),
            two_layers(true),
            Inspect::LayerMask { layer: 1 },
        ),
    );
    let name = "inspect_key_unshifted.png";
    let (unshifted, _) = plane(
        name,
        request(
            &scratch(name),
            two_layers(false),
            Inspect::LayerMask { layer: 1 },
        ),
    );
    let (a, b) = (mean(&after_shift), mean(&unshifted));
    assert!(
        b > 0.05,
        "the source's sky is blue, so the key finds it: {b}"
    );
    assert!(
        a < b * 0.5,
        "after a 150° turn little is still blue: {a} against {b}"
    );
    // The plane is the graph's own output (the grade report is not carried
    // in ConvertGraphReport; the plane's mean is checked against the layers).
    assert!(report.render.outputs.iter().any(|(n, _)| n == "inspect"));

    // One layer that turns hue, keyed on blue: its own mask is on its input.
    let name = "inspect_key_own_layer.png";
    let (own, _) = plane(
        name,
        request(
            &scratch(name),
            Grade {
                layers: vec![layer(Some(blue()), vec![hue_shift(150.0)])],
            },
            Inspect::LayerMask { layer: 0 },
        ),
    );
    assert!((mean(&own) - b).abs() < 1e-3, "{} against {b}", mean(&own));
}

/// Groups are counted in evaluation order, stage by stage, operation by
/// operation, within the layer named.
#[test]
fn a_group_mask_is_counted_across_stages() {
    let group = |p: Polygon| GradeOp::Masked {
        mask: shape_mask(p),
        opacity: 1.0,
        ops: vec![exposure(0.5)],
    };
    let grade = Grade {
        layers: vec![
            layer(None, vec![group(rect(0.0, 0.0, 0.5, 0.5))]),
            GradeLayer {
                stages: vec![
                    GradeStage {
                        space: srgb(),
                        ops: vec![exposure(0.1), group(rect(0.25, 0.0, 0.5, 1.0))],
                    },
                    GradeStage {
                        space: GradeSpace::LinearWorking,
                        ops: vec![
                            group(rect(0.5, 0.5, 1.0, 1.0)),
                            exposure(-0.1),
                            group(rect(0.0, 0.75, 1.0, 1.0)),
                        ],
                    },
                ],
                ..layer(None, vec![])
            },
        ],
    };
    // Layer 1's groups: 0 in its first stage, 1 and 2 in its second.
    let cases = [
        (0u32, 0u32, (0u32, 0u32, 1542u32, 672u32)),
        (1, 0, (771, 0, 1542, 1344)),
        (1, 1, (1542, 672, 3084, 1344)),
        (1, 2, (0, 1008, 3084, 1344)),
    ];
    for (l, g, (x0, y0, x1, y1)) in cases {
        let name = format!("inspect_group_{l}_{g}.png");
        let (img, report) = plane(
            &name,
            request(
                &scratch(&name),
                grade.clone(),
                Inspect::GroupMask { layer: l, group: g },
            ),
        );
        assert_plane_is_rect(&img, x0, y0, x1, y1, 255, &name);
        assert!(has_kind(&report, "GradeProbe"), "{name}");
    }
}

/// E37: an inspected masked layer keeps the whole frame. A masked layer
/// otherwise runs over its mask's support only, but a group inside it is
/// evaluated wherever its own mask lies, here entirely outside the layer's
/// mask, so its plane and the layer's `ran_over` are the whole frame's.
#[test]
fn an_inspected_masked_layer_runs_over_the_whole_frame() {
    let group = GradeOp::Masked {
        mask: shape_mask(rect(0.5, 0.5, 1.0, 1.0)),
        opacity: 1.0,
        ops: vec![exposure(0.5)],
    };
    let grade = Grade {
        layers: vec![layer(
            Some(shape_mask(rect(0.0, 0.0, 0.25, 0.25))),
            vec![exposure(0.2), group],
        )],
    };
    let whole = (0i64, 0i64, W, H);

    let name = "inspect_masked_layer_group.png";
    let (img, report) = plane(
        name,
        request(
            &scratch(name),
            grade.clone(),
            Inspect::GroupMask { layer: 0, group: 0 },
        ),
    );
    assert_plane_is_rect(&img, 1542, 672, W, H, 255, name);
    assert_eq!(
        inspect_rect(&report),
        whole,
        "{name}: the plane covers the whole frame"
    );

    let name = "inspect_masked_layer_own.png";
    let (img, report) = plane(
        name,
        request(&scratch(name), grade, Inspect::LayerMask { layer: 0 }),
    );
    assert_plane_is_rect(&img, 0, 0, 771, 336, 255, name);
    assert_eq!(
        inspect_rect(&report),
        whole,
        "{name}: the plane covers the whole frame"
    );
}

// ── Framed like the picture ──────────────────────────────────────────────────

/// A crop, a region and a resize do to the plane what they would have done
/// to the picture; a rotation turns it the same way.
#[test]
fn the_plane_is_framed_resized_and_cut_like_the_picture() {
    let grade = Grade {
        layers: vec![layer(Some(shape_mask(quarter_rect())), vec![exposure(1.0)])],
    };
    let inspect = Inspect::LayerMask { layer: 0 };

    // A crop: 0.2..0.8 × 0.1..0.9 is x 617..2467, y 134..1210; the rectangle
    // (771..2313 × 336..1008) moves by the crop's corner.
    let name = "inspect_cropped.png";
    let framing = Framing {
        orientation: Orientation::Normal,
        rotate_degrees: 0.0,
        rotate_resampler: Resampler::Lanczos3,
        transform: None,
        outside: None,
        crop: Some(CropRect {
            x: 0.2,
            y: 0.1,
            width: 0.6,
            height: 0.8,
        }),
    };
    let c = framing_crop(framing, W, H).unwrap();
    let (img, _) = plane(
        name,
        ConvertRequest {
            framing: Some(framing),
            ..request(&scratch(name), grade.clone(), inspect.clone())
        },
    );
    assert_eq!((c.x, c.y, c.width, c.height), (617, 134, 1850, 1076));
    assert_plane_is_rect(
        &img,
        771 - 617,
        336 - 134,
        2313 - 617,
        1008 - 134,
        255,
        "crop",
    );

    // A region (the graph plans its own context; a margin must be 0).
    let name = "inspect_region.png";
    let (img, _) = plane(
        name,
        ConvertRequest {
            region: Some(Region {
                x: 700,
                y: 300,
                width: 500,
                height: 400,
                margin: 0,
            }),
            ..request(&scratch(name), grade.clone(), inspect.clone())
        },
    );
    assert_eq!((img.width, img.height), (500, 400));
    assert_plane_is_rect(&img, 71, 36, 500, 400, 255, "region");

    // A resize to a quarter: the rectangle is exactly representable there,
    // so a hard edge stays hard in the middle of each side.
    let name = "inspect_resized.png";
    let (img, _) = plane(
        name,
        ConvertRequest {
            resize: Resize::Exact {
                width: 771,
                height: 336,
            },
            ..request(&scratch(name), grade.clone(), inspect.clone())
        },
    );
    assert_eq!((img.width, img.height), (771, 336));
    let at = |x: u32, y: u32| img.data[(y * 771 + x) as usize];
    assert_eq!(at(385, 168), 255, "the middle is selected");
    assert_eq!(at(20, 20), 0, "the corner is not");

    // A rotation turns the plane and crops it with the picture.
    let name = "inspect_rotated.png";
    let framing = Framing {
        orientation: Orientation::Normal,
        rotate_degrees: 2.0,
        rotate_resampler: Resampler::Bilinear,
        transform: None,
        outside: Some(Outside::Refuse),
        crop: Some(CropRect {
            x: 0.04,
            y: 0.04,
            width: 0.92,
            height: 0.92,
        }),
    };
    let c = framing_crop(framing, W, H).unwrap();
    let (img, _) = plane(
        name,
        ConvertRequest {
            framing: Some(framing),
            ..request(&scratch(name), grade, inspect.clone())
        },
    );
    assert_eq!((img.width, img.height), (c.width, c.height));
    // The frame's centre (1542, 672) is inside the rectangle, and the canvas
    // turns about it, so it stays selected; a corner stays unselected.
    let at = |x: u32, y: u32| img.data[(y * img.width + x) as usize];
    assert_eq!(at(1542 - c.x, 672 - c.y), 255);
    assert_eq!(at(0, 0), 0);
}

/// JPEG takes one channel, so an inspection can be written as a JPEG; the
/// plane in it is near the exact one.
#[test]
fn a_plane_can_be_written_as_a_jpeg() {
    let grade = Grade {
        layers: vec![layer(Some(shape_mask(quarter_rect())), vec![exposure(1.0)])],
    };
    let out = scratch("inspect_plane.jpg");
    let req = ConvertRequest {
        encode: Encode::Jpeg {
            quality: 90,
            subsampling: Subsampling::Grey,
            optimize: false,
            gain_map: None,
        },
        pixel: PixelSpec {
            depth: Some(Depth::Eight),
            channels: None,
        },
        ..request(&out, grade, Inspect::LayerMask { layer: 0 })
    };
    let info = probe(req.source.clone()).unwrap();
    let mut lowered =
        graph_from_convert_request(&req, &info, Uid::derive(Uid(0), "convert")).unwrap();
    let inspect_uid = lowered
        .graph
        .outputs
        .iter()
        .find(|o| o.name == "inspect")
        .unwrap()
        .from;
    let plane_img = Uid(0x9001);
    let sink = Uid(0x9002);
    lowered.graph.nodes.push(Node {
        uid: plane_img,
        name: "plane image".into(),
        kind: NodeKind::PlaneImage(pixl_engine::graph::nodes::pipeline::plane_image::PlaneImage {})
            .into(),
        curves: Vec::new(),
        inputs: vec![Input {
            port: "plane".into(),
            from: inspect_uid,
        }],
    });
    lowered.graph.nodes.push(Node {
        uid: sink,
        name: "plane sink".into(),
        kind: NodeKind::EncodeFile(
            pixl_engine::graph::nodes::pipeline::encode_file::EncodeFile {
                direct: None,
                encode: req.encode.clone(),
                signal: pixl_engine::graph::nodes::pipeline::encode_file::OutputSignal::Sdr(
                    pixl_engine::graph::nodes::pipeline::encode_file::SdrSignal {
                        space: pixl_engine::graph::nodes::pipeline::encode_file::SdrSpace::Srgb,
                        intent: RenderingIntent::RelativeColorimetric,
                        black_point_compensation: false,
                        gamut: GamutMap::Clip,
                    },
                ),
                depth: Depth::Eight,
                dither: Dither::None,
                alpha: false,
                metadata: MetadataPolicy::strip_all(),
                reset_exif_orientation: false,
            },
        )
        .into(),
        curves: Vec::new(),
        inputs: vec![Input {
            port: "image".into(),
            from: plane_img,
        }],
    });
    lowered.graph.outputs.retain(|o| o.name != "file");
    lowered.graph.outputs.push(Output {
        name: "file".into(),
        from: sink,
    });
    let render_report = render(RenderRequest {
        graph: lowered.graph.into(),
        outputs: vec!["file".into()],
        at: Time::ZERO,
        span: RenderSpan::Instant,
        roi: None,
        scale: Rational { num: 1, den: 1 },
        placement: pixl_engine::graph::Placement::Cpu,
        threads: pixl_engine::Threads::Scoped(4),
        limits: None,
        cancel: None,
        cache: None,
        resources: Resources {
            stills: lowered.stills,
            plugins: HashMap::new(),
            frame_sources: HashMap::new(),
            audio_sources: HashMap::new(),
            files: lowered.files,
            model_sessions: Vec::new(),
            fonts: HashMap::new(),
            gpu_frames: HashMap::new(),
            meshes: HashMap::new(),
            pixels: HashMap::new(),
        },
    })
    .unwrap();
    let bytes = match &render_report.outputs[0].1 {
        Value::Encoded(b) => b.as_ref().clone(),
        other => panic!("no plane file: {other:?}"),
    };
    let img = decode_engine(InputFormat::Jpeg, &bytes);
    assert_eq!((img.width, img.height, img.channels), (W, H, 1));
    let at = |x: u32, y: u32| img.data[(y * W + x) as usize];
    assert!(at(1542, 672) > 250 && at(100, 100) < 5);
}

// ── Refusals ─────────────────────────────────────────────────────────────────

fn field_of(r: Result<ConvertGraphReport, PixlError>) -> String {
    match r {
        Err(PixlError::InvalidRequest { field, .. }) => field,
        Err(PixlError::Unsupported { operation, .. }) => operation,
        other => panic!("expected a refusal by name, got {other:?}"),
    }
}

#[test]
fn an_inspection_is_refused_by_name_where_it_cannot_be_honoured() {
    let masked = Grade {
        layers: vec![
            layer(Some(shape_mask(quarter_rect())), vec![exposure(1.0)]),
            layer(None, vec![exposure(0.5)]),
        ],
    };
    let out = scratch("inspect_refused.png");
    let base = |inspect: Inspect| request(&out, masked.clone(), inspect);
    let layer0 = Inspect::LayerMask { layer: 0 };

    assert_eq!(
        field_of(convert(ConvertRequest {
            grade: None,
            ..base(layer0.clone())
        })),
        "inspect"
    );
    assert_eq!(
        field_of(convert(base(Inspect::LayerMask { layer: 1 }))),
        "inspect",
        "layer 1 has no mask"
    );
    assert_eq!(
        field_of(convert(base(Inspect::LayerMask { layer: 2 }))),
        "inspect.layer"
    );
    assert_eq!(
        field_of(convert(base(Inspect::GroupMask { layer: 5, group: 0 }))),
        "inspect.layer"
    );
    assert_eq!(
        field_of(convert(base(Inspect::GroupMask { layer: 0, group: 0 }))),
        "inspect.group",
        "layer 0 has no masked groups"
    );
    // Any colour policy (0.21.0, E39): the plane is evaluated in the
    // pipeline the request states, and gets no colour description.
    convert(ConvertRequest {
        colour: ColourPolicy::ConvertTo {
            to: ColourSpaceRef::DisplayP3,
            intent: RenderingIntent::RelativeColorimetric,
            black_point_compensation: false,
            gamut: pixl_engine::ConvertGamut::Clip,
        },
        ..base(layer0.clone())
    })
    .expect("a mask's plane under ConvertTo");
    assert_eq!(
        field_of(convert(ConvertRequest {
            metadata: MetadataPolicy::preserve_all(),
            ..base(layer0.clone())
        })),
        "metadata"
    );
    assert_eq!(
        field_of(convert(ConvertRequest {
            dither: Dither::TriangularNoise { seed: 1 },
            ..base(layer0.clone())
        })),
        "dither"
    );
    assert_eq!(
        field_of(convert(ConvertRequest {
            pixel: PixelSpec {
                depth: None,
                channels: Some(3),
            },
            ..base(layer0.clone())
        })),
        "pixel.channels"
    );
    assert_eq!(
        field_of(convert(ConvertRequest {
            encode: Encode::WebP {
                quality: 90,
                lossless: false,
                method: 4,
            },
            sink: Sink::Path(scratch("inspect_refused.webp")),
            ..base(layer0.clone())
        })),
        "coverage plane into this sink"
    );
}

// ── 0.21.0: any colour policy (E39) ──────────────────────────────────────────

/// A shape's coverage does not depend on colour, so under a `ConvertTo` it
/// is the plane `Preserve` gives, byte for byte; and the request that used
/// to be refused by `colour` now renders.
#[test]
fn a_mask_plane_is_the_same_under_any_colour_policy() {
    let grade = Grade {
        layers: vec![layer(Some(shape_mask(quarter_rect())), vec![exposure(1.0)])],
    };
    for (name, colour) in [
        (
            "inspect_e39_convert.png",
            ColourPolicy::ConvertTo {
                to: ColourSpaceRef::DisplayP3,
                intent: RenderingIntent::Perceptual,
                black_point_compensation: true,
                gamut: pixl_engine::ConvertGamut::Clip,
            },
        ),
        (
            "inspect_e39_assign.png",
            ColourPolicy::Assign {
                to: ColourSpaceRef::AdobeRgb,
            },
        ),
    ] {
        let (img, report) = plane(
            name,
            ConvertRequest {
                colour,
                ..request(
                    &scratch(name),
                    grade.clone(),
                    Inspect::LayerMask { layer: 0 },
                )
            },
        );
        assert_plane_is_rect(&img, 771, 336, 2313, 1008, 255, name);
        // The plane is a Value::Plane: it carries no colour description.
        assert!(report.render.outputs.iter().any(|(n, _)| n == "inspect"));
    }
}

// ── 0.21.0: a Qualifier's key (E77) ──────────────────────────────────────────

fn blue_key(blur_radius: u32) -> HslKey {
    HslKey {
        hue: Some(KeyBand {
            centre: 220.0,
            width: 80.0,
            softness: 30.0,
        }),
        saturation: None,
        luma: None,
        blur_radius,
        invert: false,
    }
}

fn qualifier(key: HslKey, correction: Primary) -> GradeOp {
    GradeOp::Qualifier {
        key,
        correction,
        smoothing: None,
    }
}

fn range_mask(key: HslKey) -> Mask {
    Mask {
        components: vec![MaskComponent {
            shape: MaskShape::Range(key),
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
        space: Some(srgb()),
    }
}

fn lift() -> Primary {
    Primary {
        exposure: 0.5,
        ..Primary::IDENTITY
    }
}

/// The largest difference between two 8-bit planes of one size.
fn worst_code(a: &Image, b: &Image) -> u8 {
    assert_eq!(
        (a.width, a.height, a.channels),
        (b.width, b.height, b.channels)
    );
    a.data
        .iter()
        .zip(&b.data)
        .map(|(x, y)| x.abs_diff(*y))
        .max()
        .unwrap_or(0)
}

/// A qualifier leading its layer keys what a Range mask with the same key
/// keys (`key_weight` is the one function), and one after a hue shift keys
/// the shifted picture: what a second layer's Range mask sees after a first
/// layer's shift. Within one 8-bit code (the stage's way out and back in
/// between two layers moves a float).
#[test]
fn a_qualifiers_key_is_the_key_it_applies_wherever_it_sits() {
    let name = "inspect_q_first.png";
    let (q, report) = plane(
        name,
        request(
            &scratch(name),
            Grade {
                layers: vec![layer(None, vec![qualifier(blue_key(0), lift())])],
            },
            Inspect::QualifierKey {
                layer: 0,
                qualifier: 0,
            },
        ),
    );
    assert!(has_kind(&report, "GradeProbe"));
    let name = "inspect_q_range.png";
    let (m, _) = plane(
        name,
        request(
            &scratch(name),
            Grade {
                layers: vec![layer(Some(range_mask(blue_key(0))), vec![exposure(0.5)])],
            },
            Inspect::LayerMask { layer: 0 },
        ),
    );
    assert!(mean(&q) > 0.05, "the sky is blue: {}", mean(&q));
    assert!(worst_code(&q, &m) <= 1, "{}", worst_code(&q, &m));

    // After a 150° turn, in the same layer.
    let name = "inspect_q_after_shift.png";
    let (q, _) = plane(
        name,
        request(
            &scratch(name),
            Grade {
                layers: vec![layer(
                    None,
                    vec![hue_shift(150.0), qualifier(blue_key(0), lift())],
                )],
            },
            Inspect::QualifierKey {
                layer: 0,
                qualifier: 0,
            },
        ),
    );
    let name = "inspect_q_after_shift_range.png";
    let (m, _) = plane(
        name,
        request(
            &scratch(name),
            Grade {
                layers: vec![
                    layer(None, vec![hue_shift(150.0)]),
                    layer(Some(range_mask(blue_key(0))), vec![exposure(0.5)]),
                ],
            },
            Inspect::LayerMask { layer: 1 },
        ),
    );
    assert!(worst_code(&q, &m) <= 1, "{}", worst_code(&q, &m));
}

/// Qualifiers are counted across a group's own ops, in their place; a key
/// inside a group is the whole buffer's (not cut by the group's mask), and
/// a group that selects nothing (or stands at opacity 0) is keyed anyway.
#[test]
fn a_qualifier_inside_a_group_is_counted_and_keyed_whole() {
    let alone = Grade {
        layers: vec![layer(None, vec![qualifier(blue_key(0), lift())])],
    };
    let name = "inspect_q_alone.png";
    let (want, _) = plane(
        name,
        request(
            &scratch(name),
            alone,
            Inspect::QualifierKey {
                layer: 0,
                qualifier: 0,
            },
        ),
    );
    let luma_key = HslKey {
        hue: None,
        saturation: None,
        luma: Some(KeyBand {
            centre: 0.5,
            width: 0.2,
            softness: 0.1,
        }),
        blur_radius: 0,
        invert: false,
    };
    let grouped = |p: Polygon, opacity: f32| Grade {
        layers: vec![layer(
            None,
            vec![
                // An identity correction: the buffer goes on unchanged.
                qualifier(luma_key, Primary::IDENTITY),
                GradeOp::Masked {
                    mask: shape_mask(p),
                    opacity,
                    ops: vec![qualifier(blue_key(0), lift())],
                },
            ],
        )],
    };
    for (what, grade) in [
        ("a corner group", grouped(rect(0.0, 0.0, 0.1, 0.1), 1.0)),
        // A contour must enclose an area: a sliver of the frame, about
        // nothing selected.
        ("an empty group", grouped(rect(0.5, 0.5, 0.501, 0.501), 1.0)),
        (
            "a group at opacity 0",
            grouped(rect(0.0, 0.0, 1.0, 1.0), 0.0),
        ),
    ] {
        let name = format!("inspect_q_grouped_{}.png", what.replace(' ', "_"));
        let (got, _) = plane(
            &name,
            request(
                &scratch(&name),
                grade,
                Inspect::QualifierKey {
                    layer: 0,
                    qualifier: 1,
                },
            ),
        );
        assert_eq!(got.data, want.data, "{what}");
    }
}

/// A blurred key in a region is the whole frame's key, cut; and the key is
/// the same at any thread count.
#[test]
fn a_qualifiers_key_is_cut_by_a_region_and_the_same_at_any_thread_count() {
    let grade = Grade {
        layers: vec![layer(
            None,
            vec![exposure(0.2), qualifier(blue_key(6), lift())],
        )],
    };
    let inspect = Inspect::QualifierKey {
        layer: 0,
        qualifier: 0,
    };
    let name = "inspect_q_full.png";
    let (full, _) = plane(
        name,
        request(&scratch(name), grade.clone(), inspect.clone()),
    );
    let name = "inspect_q_threads.png";
    let (one, _) = plane(
        name,
        ConvertRequest {
            threads: 1,
            ..request(&scratch(name), grade.clone(), inspect.clone())
        },
    );
    assert_eq!(full.data, one.data, "1 thread against 4");
    let name = "inspect_q_region.png";
    let (part, _) = plane(
        name,
        ConvertRequest {
            threads: 7,
            region: Some(Region {
                x: 1000,
                y: 200,
                width: 600,
                height: 500,
                margin: 0,
            }),
            ..request(&scratch(name), grade, inspect)
        },
    );
    assert_eq!((part.width, part.height), (600, 500));
    for y in 0..500u32 {
        for x in 0..600u32 {
            assert_eq!(
                part.data[(y * 600 + x) as usize],
                full.data[((y + 200) * W + x + 1000) as usize],
                "({x}, {y})"
            );
        }
    }
}

// ── 0.21.0: a mask's plane beside the picture (E38) ──────────────────────────

/// The picture `req` renders with `inspect: None`, as the bytes it wrote.
fn picture_bytes(name: &str, req: ConvertRequest) -> Vec<u8> {
    let out = scratch(name);
    convert(ConvertRequest {
        sink: Sink::Path(out.clone()),
        inspect: None,
        ..req
    })
    .unwrap_or_else(|e| panic!("{name}: {e:?}"));
    std::fs::read(&out).unwrap()
}

/// The picture with `inspect: Beside`, as the bytes it wrote, and its
/// report.
fn beside(
    name: &str,
    req: ConvertRequest,
    mask: MaskProbe,
    depth: Depth,
) -> (Vec<u8>, ConvertGraphReport) {
    let out = scratch(name);
    let report = convert(ConvertRequest {
        sink: Sink::Path(out.clone()),
        inspect: Some(Inspect::Beside { mask, depth }),
        ..req
    })
    .unwrap_or_else(|e| panic!("{name}: {e:?}"));
    (std::fs::read(&out).unwrap(), report)
}

fn beside_f32(report: &ConvertGraphReport) -> Image {
    match report
        .render
        .outputs
        .iter()
        .find(|(n, _)| n == "beside")
        .map(|(_, v)| v)
    {
        Some(Value::Image(img)) => Image {
            width: img.rect.width,
            height: img.rect.height,
            channels: img.channels,
            depth: Depth::F32,
            data: img
                .rgb
                .cpu()
                .unwrap()
                .iter()
                .flat_map(|v| v.to_ne_bytes())
                .collect(),
            meta: Meta::default(),
        },
        other => panic!("no beside image: {other:?}"),
    }
}

fn inspect_f32(report: &ConvertGraphReport) -> Image {
    plane_to_f32_image(inspect_plane_value(report))
}

/// A picture request (PNG, RGB, the picture's own rules) over `grade`.
fn picture_request(grade: Grade) -> ConvertRequest {
    ConvertRequest {
        metadata: MetadataPolicy::preserve_all(),
        inspect: None,
        ..request("", grade, Inspect::LayerMask { layer: 0 })
    }
}

/// The picture beside a plane is the render with no inspection, byte for
/// byte; the plane is the matching inspection's, byte for byte, for a
/// layer's mask, a group's and a qualifier's key — and for a layer that is
/// off, whose mask and ops are evaluated for the plane alone.
#[test]
fn beside_returns_the_picture_and_the_inspections_plane_from_one_render() {
    let grade = Grade {
        layers: vec![
            layer(Some(shape_mask(quarter_rect())), vec![exposure(1.0)]),
            layer(
                Some(range_mask(blue_key(0))),
                vec![
                    hue_shift(20.0),
                    GradeOp::Masked {
                        mask: shape_mask(rect(0.0, 0.0, 0.5, 0.5)),
                        opacity: 0.8,
                        ops: vec![qualifier(blue_key(3), lift())],
                    },
                ],
            ),
            GradeLayer {
                enabled: false,
                ..layer(
                    Some(shape_mask(rect(0.1, 0.1, 0.3, 0.9))),
                    vec![
                        GradeOp::Masked {
                            mask: shape_mask(rect(0.6, 0.0, 1.0, 1.0)),
                            opacity: 1.0,
                            ops: vec![exposure(-1.0)],
                        },
                        qualifier(blue_key(0), lift()),
                    ],
                )
            },
        ],
    };
    let want_picture = picture_bytes("beside_none.png", picture_request(grade.clone()));
    let probes = [
        (
            MaskProbe::LayerMask { layer: 0 },
            Inspect::LayerMask { layer: 0 },
        ),
        (
            MaskProbe::LayerMask { layer: 1 },
            Inspect::LayerMask { layer: 1 },
        ),
        (
            MaskProbe::GroupMask { layer: 1, group: 0 },
            Inspect::GroupMask { layer: 1, group: 0 },
        ),
        (
            MaskProbe::QualifierKey {
                layer: 1,
                qualifier: 0,
            },
            Inspect::QualifierKey {
                layer: 1,
                qualifier: 0,
            },
        ),
        (
            MaskProbe::LayerMask { layer: 2 },
            Inspect::LayerMask { layer: 2 },
        ),
        (
            MaskProbe::GroupMask { layer: 2, group: 0 },
            Inspect::GroupMask { layer: 2, group: 0 },
        ),
        (
            MaskProbe::QualifierKey {
                layer: 2,
                qualifier: 0,
            },
            Inspect::QualifierKey {
                layer: 2,
                qualifier: 0,
            },
        ),
    ];
    for (i, (probe, inspect)) in probes.into_iter().enumerate() {
        let name = format!("beside_{i}.png");
        let (picture, report) = beside(&name, picture_request(grade.clone()), probe, Depth::F32);
        assert!(picture == want_picture, "{probe:?}: the picture moved");
        assert!(
            report.render.outputs.iter().all(|(n, _)| n != "inspect"),
            "{probe:?}: the output is the picture"
        );
        let got = beside_f32(&report);
        let pname = format!("beside_{i}_plane.png");
        let (_, wreport) = plane(&pname, request(&scratch(&pname), grade.clone(), inspect));
        let want = inspect_f32(&wreport);
        assert_eq!(
            (got.width, got.height),
            (want.width, want.height),
            "{probe:?}"
        );
        assert_eq!(got.depth, Depth::F32);
        assert!(
            got.data == want.data,
            "{probe:?}: the plane is the inspection's"
        );
    }
}

/// A region, a crop and a resize cut the plane beside the picture as they
/// cut the inspection's; F32 rounds nothing; threads change no byte.
#[test]
fn beside_cuts_the_plane_like_the_picture() {
    let grade = Grade {
        layers: vec![layer(
            // A mask component's softness is its feather (blur_radius 0).
            Some(range_mask(blue_key(0))),
            vec![qualifier(blue_key(5), lift())],
        )],
    };
    let probe = MaskProbe::QualifierKey {
        layer: 0,
        qualifier: 0,
    };
    let inspect = Inspect::QualifierKey {
        layer: 0,
        qualifier: 0,
    };
    let crop = Framing {
        orientation: Orientation::Normal,
        rotate_degrees: 0.0,
        rotate_resampler: Resampler::Lanczos3,
        transform: None,
        outside: None,
        crop: Some(CropRect {
            x: 0.2,
            y: 0.1,
            width: 0.6,
            height: 0.8,
        }),
    };
    type With = Box<dyn Fn(ConvertRequest) -> ConvertRequest>;
    let cases: Vec<(&str, With)> = vec![
        (
            "region",
            Box::new(|r| ConvertRequest {
                region: Some(Region {
                    x: 700,
                    y: 300,
                    width: 500,
                    height: 400,
                    margin: 0,
                }),
                ..r
            }),
        ),
        (
            "crop",
            Box::new(move |r| ConvertRequest {
                framing: Some(crop),
                ..r
            }),
        ),
        (
            "resize",
            Box::new(|r| ConvertRequest {
                resize: Resize::Exact {
                    width: 771,
                    height: 336,
                },
                ..r
            }),
        ),
        // The picture resized in linear light, before its egress, with
        // another kernel: the plane is resized with that kernel.
        (
            "resize_linear_bilinear",
            Box::new(|r| ConvertRequest {
                resize: Resize::Exact {
                    width: 1200,
                    height: 523,
                },
                resampler: Resampler::Bilinear,
                ..r
            }),
        ),
        // Resized after the egress (`linear_resample: false`) and upward.
        (
            "resize_up_catmull_rom",
            Box::new(|r| ConvertRequest {
                resize: Resize::Exact {
                    width: 3500,
                    height: 1500,
                },
                resampler: Resampler::CatmullRom,
                ..r
            }),
        ),
    ];
    for (what, with) in cases {
        let name = format!("beside_cut_{what}.png");
        let (_, report) = beside(
            &name,
            with(picture_request(grade.clone())),
            probe,
            Depth::F32,
        );
        let got = beside_f32(&report);
        let pname = format!("beside_cut_{what}_plane.png");
        let (_, want_report) = plane(
            &pname,
            with(request(&scratch(&pname), grade.clone(), inspect.clone())),
        );
        let want = inspect_f32(&want_report);
        assert_eq!((got.width, got.height), (want.width, want.height), "{what}");
        assert!(got.data == want.data, "{what}");
    }

    let (_, f32_report) = beside(
        "beside_f32.png",
        picture_request(grade.clone()),
        probe,
        Depth::F32,
    );
    let f = beside_f32(&f32_report);
    assert_eq!(f.depth, Depth::F32);
    assert_eq!(f.data.len(), (W * H * 4) as usize);
    let floats: Vec<f32> = f
        .data
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    assert!(floats.iter().all(|v| (0.0..=1.0).contains(v)));
    let (_, one) = beside(
        "beside_one_thread.png",
        ConvertRequest {
            threads: 1,
            ..picture_request(grade.clone())
        },
        probe,
        Depth::F32,
    );
    assert!(beside_f32(&one).data == f.data, "1 thread against 4");
}

/// The group that holds the wanted key runs over the whole buffer instead
/// of its crop (so the key is the buffer's size); that leaves the picture
/// as it was only because its spatial operations sum exactly. A cropped
/// group of a sharpen and local contrast (reach > 0) holding the key, and
/// one before a key outside it (which keeps its crop): the 16-bit picture
/// is the render with no inspection, byte for byte, and each plane is the
/// matching inspection's.
#[test]
fn beside_leaves_a_spatial_group_holding_the_key_as_it_was() {
    let spatial = || {
        vec![
            GradeOp::Sharpen(Sharpen {
                amount: 2.0,
                radius: 1.5,
                detail: 0.5,
                masking: 0.2,
            }),
            GradeOp::LocalContrast(LocalContrast {
                amount: 0.8,
                radius: 0.01,
                midtones: 0.5,
            }),
        ]
    };
    let grade = Grade {
        layers: vec![layer(
            None,
            vec![
                GradeOp::Masked {
                    mask: shape_mask(rect(0.1, 0.2, 0.4, 0.6)),
                    opacity: 0.9,
                    ops: [spatial(), vec![qualifier(blue_key(2), lift())]].concat(),
                },
                GradeOp::Masked {
                    mask: shape_mask(rect(0.55, 0.3, 0.8, 0.7)),
                    opacity: 1.0,
                    ops: spatial(),
                },
                qualifier(blue_key(1), lift()),
            ],
        )],
    };
    let sixteen = |r: ConvertRequest| ConvertRequest {
        pixel: PixelSpec {
            depth: Some(Depth::Sixteen),
            channels: None,
        },
        ..r
    };
    let want_picture = picture_bytes(
        "beside_spatial_none.png",
        sixteen(picture_request(grade.clone())),
    );
    let probes = [
        (
            MaskProbe::QualifierKey {
                layer: 0,
                qualifier: 0,
            },
            Inspect::QualifierKey {
                layer: 0,
                qualifier: 0,
            },
        ),
        (
            MaskProbe::QualifierKey {
                layer: 0,
                qualifier: 1,
            },
            Inspect::QualifierKey {
                layer: 0,
                qualifier: 1,
            },
        ),
        (
            MaskProbe::GroupMask { layer: 0, group: 1 },
            Inspect::GroupMask { layer: 0, group: 1 },
        ),
    ];
    for (i, (probe, inspect)) in probes.into_iter().enumerate() {
        let name = format!("beside_spatial_{i}.png");
        let (picture, report) = beside(
            &name,
            sixteen(picture_request(grade.clone())),
            probe,
            Depth::F32,
        );
        assert!(picture == want_picture, "{probe:?}: the picture moved");
        let got = beside_f32(&report);
        let pname = format!("beside_spatial_{i}_plane.png");
        let (_, want_report) = plane(&pname, request(&scratch(&pname), grade.clone(), inspect));
        let want = inspect_f32(&want_report);
        assert_eq!((got.width, got.height), (want.width, want.height));
        assert!(
            got.data == want.data,
            "{probe:?}: the plane is the inspection's"
        );
    }
}

/// Beside under the master, through a region: the picture is the plain
/// render's (the same region, no inspection) and the plane is the picture's
/// size, the full render's plane cut.
#[test]
fn beside_under_the_master_is_the_pictures_size_and_cut() {
    let grade = Grade {
        layers: vec![layer(
            Some(shape_mask(rect(0.2, 0.2, 0.7, 0.8))),
            vec![exposure(0.7)],
        )],
    };
    let master = |region: Option<Region>, inspect: Option<Inspect>| {
        convert(ConvertRequest {
            sink: Sink::Bytes,
            encode: Encode::Pixels {
                sample: PixelSample::U16,
            },
            pixel: PixelSpec {
                depth: Some(Depth::Sixteen),
                channels: Some(3),
            },
            colour: ColourPolicy::Master {
                headroom: false,
                // Stated, as a region needs (a region cannot measure the
                // whole picture's peak or reach); the whole render too, so
                // the two render alike.
                peak: MasterPeak::Nits(203.0),
                ceiling: None,
                reach: MasterReach::Stated(1.0),
                look: RawLook::Colorimetric,
                float: MasterFloat::LinearPixlRgb,
                companion: None,
            },
            region,
            inspect,
            ..picture_request(grade.clone())
        })
        .unwrap_or_else(|e| panic!("{e:?}"))
    };
    let probe = Some(Inspect::Beside {
        mask: MaskProbe::LayerMask { layer: 0 },
        depth: Depth::F32,
    });
    let full_report = master(None, probe.clone());
    let full = beside_f32(&full_report);
    assert_eq!((full.width, full.height), (W, H));
    let (x, y, w, h) = (500u32, 200u32, 900u32, 700u32);
    let region = Some(Region {
        x,
        y,
        width: w,
        height: h,
        margin: 0,
    });
    let plain = master(region, None);
    let with = master(region, probe);
    let (plain_bytes, with_bytes) = (written_bytes(&plain), written_bytes(&with));
    assert!(with_bytes == plain_bytes, "the picture moved");
    assert_eq!(with_bytes.len(), w as usize * h as usize * 6);
    let got = beside_f32(&with);
    assert_eq!((got.width, got.height), (w, h));
    let full_f32: Vec<f32> = full
        .data
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let got_f32: Vec<f32> = got
        .data
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let mut want = Vec::with_capacity((w * h) as usize);
    for row in y..y + h {
        let start = (row * W + x) as usize;
        want.extend_from_slice(&full_f32[start..start + w as usize]);
    }
    assert!(got_f32 == want, "the region's plane is the full plane cut");
}

/// An HDR source with an SDR look that reads past its pixels renders a
/// region wider than asked and cuts the asked-for output out before the
/// egress (`sdr_keep`, Pass 131): the plane beside it is cut the same way,
/// so it is the picture's size and the full render's plane cut.
#[test]
fn beside_with_an_sdr_look_is_cut_to_the_asked_region() {
    const PQ: &str = "pq_test.heic"; // 1200x523 10-bit BT.2020 PQ
    let (fw, _fh) = (1200u32, 523u32);
    let grade = Grade {
        layers: vec![layer(
            Some(shape_mask(rect(0.25, 0.2, 0.75, 0.8))),
            vec![exposure(0.5)],
        )],
    };
    let look = Grade {
        layers: vec![layer(
            None,
            vec![GradeOp::Sharpen(Sharpen {
                amount: 1.5,
                radius: 2.0,
                detail: 0.5,
                masking: 0.0,
            })],
        )],
    };
    let render = |region: Option<Region>, inspect: Option<Inspect>| {
        convert(ConvertRequest {
            source: Source::Path(fixture(PQ)),
            input: InputFormat::Heif,
            sink: Sink::Bytes,
            encode: Encode::Pixels {
                sample: PixelSample::U16,
            },
            pixel: PixelSpec {
                depth: Some(Depth::Sixteen),
                channels: Some(3),
            },
            hdr: Some(HdrWorking {
                reference_white_nits: 203.0,
                peak_nits: 1000.0,
                limit: HdrLimit::Clip,
            }),
            sdr: Some(SdrRendition {
                to: ColourSpaceRef::Srgb,
                operator: ToneMapOperator::Bt2390,
                mode: ToneMapMode::PerChannel,
                source_peak_nits: 1000.0,
                target_peak_nits: 203.0,
                gamut: GamutMap::Compress,
                intent: RenderingIntent::RelativeColorimetric,
                black_point_compensation: true,
                grade: Some(look.clone()),
            }),
            region,
            inspect,
            ..picture_request(grade.clone())
        })
        .unwrap_or_else(|e| panic!("{e:?}"))
    };
    let probe = Some(Inspect::Beside {
        mask: MaskProbe::LayerMask { layer: 0 },
        depth: Depth::F32,
    });
    let full_report = render(None, probe.clone());
    let full = beside_f32(&full_report);
    let (x, y, w, h) = (400u32, 150u32, 300u32, 200u32);
    let region = Some(Region {
        x,
        y,
        width: w,
        height: h,
        margin: 0,
    });
    let plain = render(region, None);
    let with = render(region, probe);
    let (plain_bytes, with_bytes) = (written_bytes(&plain), written_bytes(&with));
    assert!(with_bytes == plain_bytes, "the picture moved");
    assert!(with.render.nodes.iter().any(|n| n.kind == "GradeOps"));
    let got = beside_f32(&with);
    assert_eq!((got.width, got.height), (w, h));
    let full_f32: Vec<f32> = full
        .data
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let got_f32: Vec<f32> = got
        .data
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let mut want = Vec::with_capacity((w * h) as usize);
    for row in y..y + h {
        let start = (row * fw + x) as usize;
        want.extend_from_slice(&full_f32[start..start + w as usize]);
    }
    assert!(got_f32 == want, "the region's plane is the full plane cut");
}

#[test]
fn beside_is_refused_by_its_mask_fields() {
    let grade = Grade {
        layers: vec![layer(None, vec![qualifier(blue_key(0), lift())])],
    };
    let field = |mask: MaskProbe, grade: Option<Grade>| {
        field_of(convert(ConvertRequest {
            inspect: Some(Inspect::Beside {
                mask,
                depth: Depth::Eight,
            }),
            grade,
            ..picture_request(Grade { layers: Vec::new() })
        }))
    };
    assert_eq!(
        field(MaskProbe::LayerMask { layer: 0 }, None),
        "inspect.mask"
    );
    assert_eq!(
        field(MaskProbe::LayerMask { layer: 0 }, Some(grade.clone())),
        "inspect.mask",
        "layer 0 has no mask"
    );
    assert_eq!(
        field(MaskProbe::LayerMask { layer: 3 }, Some(grade.clone())),
        "inspect.mask.layer"
    );
    assert_eq!(
        field(
            MaskProbe::GroupMask { layer: 0, group: 0 },
            Some(grade.clone())
        ),
        "inspect.mask.group"
    );
    assert_eq!(
        field(
            MaskProbe::QualifierKey {
                layer: 0,
                qualifier: 1
            },
            Some(grade.clone())
        ),
        "inspect.mask.qualifier"
    );
    assert_eq!(
        field_of(convert(request(
            &scratch("inspect_q_refused.png"),
            grade,
            Inspect::QualifierKey {
                layer: 0,
                qualifier: 2
            }
        ))),
        "inspect.qualifier"
    );
}

// ── 0.21.0: soft proofing's gamut warning (E22) ──────────────────────────────

/// A 64×32 Display P3 PNG (CICP 12/13): the left half P3's own green, the
/// right half a mid grey.
fn p3_green_and_grey() -> String {
    // Written once: the tests that read it run at the same time.
    static PATH: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    PATH.get_or_init(|| {
        let (w, h) = (64u32, 32u32);
        let mut data = Vec::new();
        for _y in 0..h {
            for x in 0..w {
                data.extend_from_slice(if x < w / 2 {
                    &[0, 255, 0]
                } else {
                    &[128, 128, 128]
                });
            }
        }
        let img = Image {
            width: w,
            height: h,
            channels: 3,
            depth: Depth::Eight,
            data,
            meta: Meta {
                cicp: Some(Cicp {
                    primaries: 12,
                    transfer: 13,
                    matrix: 0,
                    full_range: true,
                }),
                ..Meta::default()
            },
        };
        let bytes = encode_png_bytes(&img);
        let path = scratch("inspect_p3_green_grey.png");
        std::fs::write(&path, bytes).unwrap();
        path
    })
    .clone()
}

fn gamut_request(source: &str, sink: &str, to: ColourSpaceRef, scale: f32) -> ConvertRequest {
    ConvertRequest {
        source: Source::Path(source.to_string()),
        grade: None,
        ..request(
            sink,
            Grade { layers: Vec::new() },
            Inspect::GamutWarning {
                to,
                intent: RenderingIntent::RelativeColorimetric,
                black_point_compensation: false,
                scale,
            },
        )
    }
}

/// P3's green lies outside sRGB (several ΔE2000 from the green sRGB clips
/// it to) and on P3's own edge; a mid grey lies inside both. Against sRGB
/// at a scale of 1 ΔE2000 the green half is full and the grey half 0;
/// against P3 itself every pixel is 0.
#[test]
fn the_gamut_warning_is_the_distance_to_what_the_profile_can_make() {
    let source = p3_green_and_grey();
    let name = "inspect_gamut_srgb.png";
    let (img, report) = plane(
        name,
        gamut_request(&source, &scratch(name), ColourSpaceRef::Srgb, 1.0),
    );
    assert_eq!((img.width, img.height, img.channels), (64, 32, 1));
    assert!(has_kind(&report, "InspectPlane"));
    let srgb_data = img.data.clone();
    for y in 0..32u32 {
        for x in 0..64u32 {
            let v = img.data[(y * 64 + x) as usize];
            if x < 32 {
                assert_eq!(v, 255, "the green at ({x}, {y}) is ≥ 1 ΔE2000 outside sRGB");
            } else {
                assert_eq!(v, 0, "the grey at ({x}, {y}) is inside sRGB");
            }
        }
    }
    let name = "inspect_gamut_p3.png";
    let (img, _) = plane(
        name,
        gamut_request(&source, &scratch(name), ColourSpaceRef::DisplayP3, 1.0),
    );
    assert!(img.data.iter().all(|&v| v == 0), "P3 holds its own colours");

    // The same plane at any thread count, and a region is its cut.
    let name = "inspect_gamut_threads.png";
    let (threads_plane, _) = plane(
        name,
        ConvertRequest {
            threads: 1,
            ..gamut_request(&source, &scratch(name), ColourSpaceRef::Srgb, 1.0)
        },
    );
    assert_eq!(threads_plane.data, srgb_data, "1 thread against 4");
    let name = "inspect_gamut_region.png";
    let (part, _) = plane(
        name,
        ConvertRequest {
            region: Some(Region {
                x: 24,
                y: 4,
                width: 16,
                height: 8,
                margin: 0,
            }),
            ..gamut_request(&source, &scratch(name), ColourSpaceRef::Srgb, 1.0)
        },
    );
    assert_eq!((part.width, part.height), (16, 8));
    for y in 0..8u32 {
        for x in 0..16u32 {
            let want = if x + 24 < 32 { 255 } else { 0 };
            assert_eq!(part.data[(y * 16 + x) as usize], want, "({x}, {y})");
        }
    }
}

#[test]
fn the_gamut_warning_is_refused_by_name() {
    let source = p3_green_and_grey();
    let out = scratch("inspect_gamut_refused.png");
    let base = || gamut_request(&source, &out, ColourSpaceRef::Srgb, 4.0);
    let with = |inspect: Inspect| ConvertRequest {
        inspect: Some(inspect),
        ..base()
    };
    let warning = |to: ColourSpaceRef, scale: f32| Inspect::GamutWarning {
        to,
        intent: RenderingIntent::Perceptual,
        black_point_compensation: true,
        scale,
    };
    assert_eq!(
        field_of(convert(with(warning(ColourSpaceRef::Srgb, 0.0)))),
        "inspect.scale"
    );
    assert_eq!(
        field_of(convert(with(warning(ColourSpaceRef::Srgb, f32::NAN)))),
        "inspect.scale"
    );
    assert_eq!(
        field_of(convert(with(warning(ColourSpaceRef::Rec2100Pq, 4.0)))),
        "inspect.to"
    );
    assert_eq!(
        field_of(convert(with(warning(
            ColourSpaceRef::Icc(vec![1, 2, 3]),
            4.0
        )))),
        "inspect.to"
    );
    assert_eq!(
        field_of(convert(ConvertRequest {
            colour: ColourPolicy::Expand {
                to: ColourSpaceRef::Rec2100Pq,
                operator: ExpandOperator::Linear {
                    sdr_white_nits: 203.0
                },
                peak_nits: 1000.0,
                limit: HdrLimit::Clip,
            },
            ..base()
        })),
        "inspect"
    );
    assert_eq!(
        field_of(convert(ConvertRequest {
            pixel: PixelSpec {
                depth: None,
                channels: Some(3),
            },
            ..base()
        })),
        "pixel.channels"
    );
}

/// The plane against `to` with `intent` and BPC, at a scale of 1 ΔE2000,
/// as the 8-bit codes it wrote.
fn gamut_plane(
    name: &str,
    to: ColourSpaceRef,
    intent: RenderingIntent,
    black_point_compensation: bool,
) -> Image {
    let source = p3_green_and_grey();
    let (img, _) = plane(
        name,
        ConvertRequest {
            inspect: Some(Inspect::GamutWarning {
                to: to.clone(),
                intent,
                black_point_compensation,
                scale: 1.0,
            }),
            ..gamut_request(&source, &scratch(name), to, 1.0)
        },
    );
    assert_eq!((img.width, img.height, img.channels), (64, 32, 1), "{name}");
    img
}

/// A built-in profile's ICC bytes, as PIXL writes them into a PNG: sRGB RGB,
/// or sRGB's curve as a grey profile.
fn profile_bytes(grey: bool) -> Vec<u8> {
    let (channels, data) = if grey {
        (1u8, vec![128u8])
    } else {
        (3u8, vec![128u8, 128, 128])
    };
    let img = Image {
        width: 1,
        height: 1,
        channels,
        depth: Depth::Eight,
        data,
        meta: Meta {
            cicp: Some(Cicp {
                primaries: 1,
                transfer: 13,
                matrix: 0,
                full_range: true,
            }),
            ..Meta::default()
        },
    };
    let req = ConvertRequest {
        source: Source::Bytes(encode_png_bytes(&img)),
        sink: Sink::Bytes,
        input: InputFormat::Png,
        encode: Encode::Png {
            compression: PngCompression::Fast,
            filter: PngFilter::NoFilter,
        },
        metadata: MetadataPolicy {
            icc: true,
            ..MetadataPolicy::strip_all()
        },
        colour: ColourPolicy::ConvertTo {
            to: ColourSpaceRef::Srgb,
            intent: RenderingIntent::RelativeColorimetric,
            black_point_compensation: false,
            gamut: pixl_engine::ConvertGamut::Clip,
        },
        grade: None,
        inspect: None,
        ..request(
            "",
            Grade { layers: Vec::new() },
            Inspect::LayerMask { layer: 0 },
        )
    };
    let report = convert(req).expect("write a profile");
    let bytes = written_bytes(&report);
    let reader = png::Decoder::new(Cursor::new(&bytes)).read_info().unwrap();
    reader
        .info()
        .icc_profile
        .as_ref()
        .expect("an ICC profile")
        .to_vec()
}

/// The largest code over the left (P3 green) and right (grey) halves.
fn halves(img: &Image) -> ((u8, u8), (u8, u8)) {
    let (mut green, mut grey) = ((u8::MAX, 0u8), (u8::MAX, 0u8));
    for y in 0..img.height {
        for x in 0..img.width {
            let v = img.data[(y * img.width + x) as usize];
            let half = if x < img.width / 2 {
                &mut green
            } else {
                &mut grey
            };
            *half = (half.0.min(v), half.1.max(v));
        }
    }
    (green, grey)
}

/// An output profile stated as ICC bytes (the sRGB profile PIXL builds,
/// written out) proofs as the built-in space does, within a code; a grey
/// output profile (sRGB's curve, no chroma) holds the grey and none of the
/// green.
#[test]
fn the_gamut_warning_reads_an_rgb_and_a_grey_icc_profile() {
    let rel = RenderingIntent::RelativeColorimetric;
    let builtin = gamut_plane(
        "inspect_gamut_builtin.png",
        ColourSpaceRef::Srgb,
        rel,
        false,
    );
    let srgb_icc = profile_bytes(false);
    let icc = gamut_plane(
        "inspect_gamut_icc_srgb.png",
        ColourSpaceRef::Icc(srgb_icc),
        rel,
        false,
    );
    assert!(
        worst_code(&builtin, &icc) <= 1,
        "the sRGB ICC proofs as the built-in sRGB"
    );
    let (green, grey) = halves(&icc);
    assert_eq!(green.0, 255, "P3 green is outside sRGB");
    assert!(grey.1 <= 1, "a grey is inside sRGB: {}", grey.1);

    let grey_icc = profile_bytes(true);
    let mono = gamut_plane(
        "inspect_gamut_icc_grey.png",
        ColourSpaceRef::Icc(grey_icc),
        rel,
        false,
    );
    let (green, grey) = halves(&mono);
    assert_eq!(green.0, 255, "a grey profile makes no green");
    assert!(
        grey.1 <= 25,
        "a neutral is inside a grey profile (≤ 0.1 ΔE2000): {}",
        grey.1
    );
}

/// The intents and black point compensation. On a matrix-shaper profile
/// (sRGB) every intent is the same colorimetric matrix, so P3's green stays
/// a full warning under all of them; the colorimetric intents (relative and
/// absolute, whose way back is absolute too) bring the grey back where it
/// was. What a perceptual table does to in-gamut colours needs a LUT
/// profile, which no fixture holds (`docs/engine/geometry.md`).
#[test]
fn the_gamut_warning_under_each_intent_and_bpc() {
    for intent in [
        RenderingIntent::Perceptual,
        RenderingIntent::RelativeColorimetric,
        RenderingIntent::Saturation,
        RenderingIntent::AbsoluteColorimetric,
    ] {
        for bpc in [false, true] {
            let name = format!("inspect_gamut_{intent:?}_{bpc}.png");
            let img = gamut_plane(&name, ColourSpaceRef::Srgb, intent, bpc);
            let (green, grey) = halves(&img);
            assert_eq!(green.0, 255, "{intent:?}, bpc {bpc}: the green");
            let colorimetric = matches!(
                intent,
                RenderingIntent::RelativeColorimetric | RenderingIntent::AbsoluteColorimetric
            );
            if colorimetric && !bpc {
                assert!(grey.1 <= 2, "{intent:?}: the grey came back at {}", grey.1);
            }
        }
    }
    // Refused before a byte of the source is read.
    assert_eq!(
        field_of(convert(ConvertRequest {
            source: Source::Path(scratch("inspect_gamut_no_such_source.png")),
            ..gamut_request(
                &p3_green_and_grey(),
                &scratch("inspect_gamut_unread.png"),
                ColourSpaceRef::Icc(vec![1, 2, 3]),
                1.0,
            )
        })),
        "inspect.to"
    );
}
