//! Import through the public API: small files written here, whose pixels
//! follow from what they say. Every picture is 20 × 20.

#[path = "common/cmyk.rs"]
mod cmyk;
#[path = "common/import.rs"]
mod import;

use import::{alpha, output};
use pixl_engine::graph::lower::convert::Written;
use pixl_engine::graph::lower::layered_files::{
    LayeredGraph, graph_from_gif, graph_from_psd, graph_from_tiff,
};
use pixl_engine::graph::nodes::pipeline::SourceColour;
use pixl_engine::graph::{ImageValue, Resources, Uid};
use pixl_engine::{
    ColourPolicy, ColourSpaceRef, ConvertRequest, Depth, Dither, Encode, InputFormat, Limits,
    MetadataPolicy, PixelSpec, PixlError, PngCompression, PngFilter, Resampler, Resize, Sink,
    Source, Time, convert, probe,
};
use std::sync::Arc;

const FULL: [u32; 4] = [0, 0, 20, 20];

/// A layer record of a PSD: raw channels, Normal and opaque unless said.
#[derive(Clone)]
struct Layer {
    /// `[top, left, bottom, right]`.
    rect: [u32; 4],
    value: u8,
    alpha: u8,
    /// The RGBA of each pixel of `rect`, in place of `value` and `alpha`.
    pixels: Option<Vec<[u8; 4]>>,
    blend: [u8; 4],
    clipped: bool,
    opacity: u8,
    hidden: bool,
    /// A grey file's layer has one colour channel.
    colour_channels: i16,
    /// A user mask: its rectangle, its value inside and outside it.
    mask: Option<([u32; 4], u8, u8)>,
    /// Tagged blocks of the record.
    blocks: Vec<([u8; 4], Vec<u8>)>,
    /// The Blend If ranges, eight bytes a channel, the composite grey first.
    ranges: Vec<u8>,
    /// The mask record's density of the user mask.
    density: Option<u8>,
}

impl Layer {
    fn grey(rect: [u32; 4], value: u8) -> Layer {
        Layer {
            rect,
            value,
            alpha: 255,
            pixels: None,
            blend: *b"norm",
            clipped: false,
            opacity: 255,
            hidden: false,
            colour_channels: 3,
            mask: None,
            blocks: Vec::new(),
            ranges: Vec::new(),
            density: None,
        }
    }

    /// The divider below a group's layers, and the folder record above them
    /// (`pass` for Pass Through).
    fn group(children: Vec<Layer>, folder: Layer, pass: bool) -> Vec<Layer> {
        let section = |kind: u32| (*b"lsct", kind.to_be_bytes().to_vec());
        let empty = Layer::grey([0; 4], 0);
        let mut divider = empty.clone();
        divider.blocks.push(section(3));
        let mut folder = Layer {
            rect: [0; 4],
            ..folder
        };
        let mut block = section(1);
        block.1.extend(b"8BIM");
        block.1.extend(if pass { b"pass" } else { b"norm" });
        folder.blocks.push(block);
        std::iter::once(divider)
            .chain(children)
            .chain([folder])
            .collect()
    }

    /// The record, and the channel data that follows all records, in `form`.
    fn bytes(&self, form: Form) -> (Vec<u8>, Vec<u8>) {
        let area = |r: [u32; 4]| ((r[2] - r[0]) * (r[3] - r[1])) as usize;
        let mut record = self.rect.map(u32::to_be_bytes).concat();
        let plane = |k: usize, flat: u8| match &self.pixels {
            Some(p) => p.iter().map(|p| p[k]).collect(),
            None => vec![flat; area(self.rect)],
        };
        let width = |r: [u32; 4]| (r[3] - r[1]) as usize;
        let mut channels: Vec<(i16, Vec<u8>, usize)> = (0..self.colour_channels)
            .map(|id| (id, plane(id as usize, self.value), width(self.rect)))
            .collect();
        channels.push((-1, plane(3, self.alpha), width(self.rect)));
        if let Some((rect, inside, _)) = self.mask {
            channels.push((-2, vec![inside; area(rect)], width(rect)));
        }
        record.extend((channels.len() as u16).to_be_bytes());
        let mut pixels = Vec::new();
        for (id, plane, width) in channels {
            // A deeper file holds the same values: `v / 255` of full scale.
            let plane: Vec<u8> = match form.depth {
                16 => plane
                    .iter()
                    .flat_map(|&v| (u16::from(v) * 257).to_be_bytes())
                    .collect(),
                32 => plane
                    .iter()
                    .flat_map(|&v| (f32::from(v) / 255.0).to_be_bytes())
                    .collect(),
                _ => plane,
            };
            let data = form.encode(&[plane], width * usize::from(form.depth) / 8);
            record.extend(id.to_be_bytes());
            form.length(&mut record, data.len() + 2);
            pixels.extend(form.compression.to_be_bytes());
            pixels.extend(data);
        }
        record.extend(b"8BIM");
        record.extend(self.blend);
        let flags = if self.hidden { 2 } else { 0 };
        record.extend([self.opacity, u8::from(self.clipped), flags, 0]);
        let mut extra = Vec::new();
        match self.mask {
            Some((rect, _, outside)) => {
                extra.extend(20u32.to_be_bytes());
                extra.extend(rect.map(u32::to_be_bytes).concat());
                // Flag bit 4: parameters follow, here the density alone.
                match self.density {
                    Some(density) => extra.extend([outside, 0x10, 1, density]),
                    None => extra.extend([outside, 0, 0, 0]),
                }
            }
            None => extra.extend(0u32.to_be_bytes()),
        }
        // The blending ranges, then an empty name padded to four bytes.
        extra.extend((self.ranges.len() as u32).to_be_bytes());
        extra.extend(&self.ranges);
        extra.extend([0; 4]);
        for (key, data) in &self.blocks {
            extra.extend(b"8BIM");
            extra.extend(key);
            extra.extend((data.len() as u32).to_be_bytes());
            extra.extend(data);
            extra.extend(vec![0; data.len() % 2]);
        }
        record.extend((extra.len() as u32).to_be_bytes());
        record.extend(extra);
        (record, pixels)
    }
}

/// How a file is written: PSD or PSB (version 2, wider lengths), its planes
/// raw (0) or PackBits (1).
#[derive(Clone, Copy)]
struct Form {
    psb: bool,
    compression: u16,
    depth: u16,
}

const RAW: Form = Form {
    psb: false,
    compression: 0,
    depth: 8,
};

impl Form {
    fn length(self, out: &mut Vec<u8>, n: usize) {
        if self.psb {
            out.extend((n as u64).to_be_bytes());
        } else {
            out.extend((n as u32).to_be_bytes());
        }
    }

    /// Planes of rows `width` long: as they are, or every row's count and
    /// then every row as one literal packet.
    fn encode(self, planes: &[Vec<u8>], width: usize) -> Vec<u8> {
        if self.compression == 0 {
            return planes.concat();
        }
        let rows = || planes.iter().flat_map(|p| p.chunks(width.max(1)));
        let mut out = Vec::new();
        for row in rows() {
            let n = row.len() + 1;
            if self.psb {
                out.extend((n as u32).to_be_bytes());
            } else {
                out.extend((n as u16).to_be_bytes());
            }
        }
        for row in rows() {
            out.push((row.len() - 1) as u8);
            out.extend(row);
        }
        out
    }
}

/// A PSD of 20 × 20 whose layers, bottom first, are `layers` (grey if their
/// colour is one channel), with `icc` as its profile and `merged` as its
/// merged image, black if unstated.
fn psd_file(
    layers: &[Layer],
    icc: Option<&[u8]>,
    merged: Option<&[Vec<u8>]>,
    form: Form,
) -> Vec<u8> {
    let channels = layers.first().map_or(3, |l| l.colour_channels as u16);
    let layers: Vec<_> = layers.iter().map(|l| l.bytes(form)).collect();
    let mut out = b"8BPS".to_vec();
    out.extend(if form.psb { 2u16 } else { 1 }.to_be_bytes());
    out.extend([0; 6]);
    out.extend(channels.to_be_bytes());
    out.extend([20u32.to_be_bytes(), 20u32.to_be_bytes()].concat());
    out.extend(form.depth.to_be_bytes());
    // Grayscale, CMYK or RGB by the colour channels.
    let mode: u16 = match channels {
        1 => 1,
        4 => 4,
        _ => 3,
    };
    out.extend(mode.to_be_bytes());
    out.extend(0u32.to_be_bytes());
    let mut resources = Vec::new();
    if let Some(icc) = icc {
        resources.extend(b"8BIM");
        resources.extend(1039u16.to_be_bytes());
        resources.extend([0, 0]);
        resources.extend((icc.len() as u32).to_be_bytes());
        resources.extend(icc);
        resources.extend(vec![0; icc.len() % 2]);
    }
    out.extend((resources.len() as u32).to_be_bytes());
    out.extend(resources);
    let mut section = Vec::new();
    if !layers.is_empty() {
        let mut info = (layers.len() as i16).to_be_bytes().to_vec();
        info.extend(layers.iter().flat_map(|l| &l.0));
        info.extend(layers.iter().flat_map(|l| &l.1));
        if form.depth == 8 {
            form.length(&mut section, info.len());
            section.extend(info);
        } else {
            // A deeper document keeps its layers in the `Lr16` or `Lr32`
            // block after an empty layer info and global mask.
            form.length(&mut section, 0);
            section.extend(0u32.to_be_bytes());
            section.extend(if form.depth == 16 {
                b"8BIMLr16"
            } else {
                b"8BIMLr32"
            });
            form.length(&mut section, info.len());
            section.extend(&info);
            section.extend(vec![0; (4 - info.len() % 4) % 4]);
        }
    }
    form.length(&mut out, section.len());
    out.extend(section);
    match merged {
        Some(planes) => {
            out.extend(form.compression.to_be_bytes());
            out.extend(form.encode(planes, 20));
        }
        None => out.extend(vec![0; 2 + usize::from(channels) * 400]),
    }
    out
}

fn psd(layers: &[Layer]) -> Vec<u8> {
    psd_file(layers, None, None, RAW)
}

fn srgb() -> SourceColour {
    SourceColour::Stated {
        space: ColourSpaceRef::Srgb,
    }
}

fn layered(file: &[u8], limits: Option<Limits>) -> Result<LayeredGraph, PixlError> {
    graph_from_psd(
        file,
        &srgb(),
        &ColourSpaceRef::Srgb,
        limits.as_ref(),
        Uid(1),
    )
}

/// The `"image"` output of a layered file's graph.
fn rendered(read: LayeredGraph) -> Arc<ImageValue> {
    let resources = Resources {
        stills: read.stills.into_iter().collect(),
        ..Resources::empty()
    };
    output("image", read.graph, resources, Time::ZERO)
}

/// `file` converted to an 8-bit PNG as stored: its channels and samples.
fn flat(
    file: &[u8],
    input: InputFormat,
    limits: Option<Limits>,
) -> Result<(usize, Vec<u8>), PixlError> {
    let report = convert(ConvertRequest {
        source: Source::Bytes(file.to_vec()),
        sink: Sink::Bytes,
        input,
        resize: Resize::None,
        resampler: Resampler::Bilinear,
        pixel: PixelSpec::keep(),
        encode: Encode::Png {
            compression: PngCompression::Fast,
            filter: PngFilter::NoFilter,
        },
        metadata: MetadataPolicy::preserve_all(),
        colour: ColourPolicy::Assign {
            to: ColourSpaceRef::Srgb,
        },
        raw: None,
        upscaler: None,
        grade: None,
        dither: Dither::None,
        hdr: None,
        threads: 2,
        limits,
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
    })?;
    let Written::Bytes(bytes) = report.written else {
        panic!("a bytes sink returns bytes");
    };
    let mut reader = png::Decoder::new(std::io::Cursor::new(bytes))
        .read_info()
        .unwrap();
    let mut data = vec![0; reader.output_buffer_size().unwrap()];
    let info = reader.next_frame(&mut data).unwrap();
    Ok((info.color_type.samples(), data))
}

/// sRGB's decoding curve (IEC 61966-2-1).
fn light(code: f64) -> f64 {
    let v = code / 255.0;
    if v <= 0.040_45 {
        v / 12.92
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    }
}

/// The first colour sample and the alpha at `(x, y)` of a rendered picture.
fn sample(i: &ImageValue, x: usize, y: usize) -> (f64, f64) {
    let at = y * 20 + x;
    (
        f64::from(i.rgb.cpu().unwrap()[at * i.channels as usize]),
        f64::from(alpha(i, x, y)),
    )
}

/// Groups, masks, clipping and hidden layers over an opaque or half grey:
/// what both readers make of `(3, 3)` and `(15, 3)`, each as `(code, alpha)`.
/// Where the mix is partial the flat reader mixes codes and the graph light.
#[test]
fn a_psd_reads_the_same_flat_and_as_a_graph() {
    let base = Layer::grey(FULL, 100);
    let white = Layer::grey(FULL, 255);
    let folder = Layer::grey(FULL, 0);
    let dim = Layer {
        opacity: 128,
        ..folder.clone()
    };
    let left = Layer {
        mask: Some(([0, 0, 20, 10], 255, 0)),
        ..folder.clone()
    };
    let over = |children: Vec<Layer>, folder: Layer, pass: bool| {
        let mut layers = vec![base.clone()];
        layers.extend(Layer::group(children, folder, pass));
        layers
    };
    let half = 128.0 / 255.0;
    // The share of white at each pixel, and the alpha in codes.
    let cases: Vec<(&str, Vec<Layer>, [f64; 2], u8)> = vec![
        (
            "a hidden pass-through group",
            over(
                vec![white.clone()],
                Layer {
                    hidden: true,
                    ..folder.clone()
                },
                true,
            ),
            [0.0, 0.0],
            255,
        ),
        (
            "a hidden isolated group",
            over(
                vec![white.clone()],
                Layer {
                    hidden: true,
                    ..folder.clone()
                },
                false,
            ),
            [0.0, 0.0],
            255,
        ),
        (
            "a pass-through group at 0",
            over(
                vec![white.clone()],
                Layer {
                    opacity: 0,
                    ..folder.clone()
                },
                true,
            ),
            [0.0, 0.0],
            255,
        ),
        (
            "a hidden layer",
            vec![
                base.clone(),
                Layer {
                    hidden: true,
                    ..white.clone()
                },
            ],
            [0.0, 0.0],
            255,
        ),
        (
            "a half pass-through group",
            over(vec![white.clone()], dim.clone(), true),
            [half, half],
            255,
        ),
        (
            "a half isolated group",
            over(vec![white.clone()], dim.clone(), false),
            [half, half],
            255,
        ),
        (
            "a masked pass-through group",
            over(vec![white.clone()], left.clone(), true),
            [1.0, 0.0],
            255,
        ),
        (
            "a masked isolated group",
            over(vec![white.clone()], left.clone(), false),
            [1.0, 0.0],
            255,
        ),
        (
            "a layer mask and its colour outside",
            vec![
                base.clone(),
                Layer {
                    mask: Some(([0, 0, 20, 10], 0, 255)),
                    ..white.clone()
                },
            ],
            [0.0, 1.0],
            255,
        ),
        (
            "a layer reaching off the canvas",
            vec![base.clone(), Layer::grey([0, 10, 20, 40], 255)],
            [0.0, 1.0],
            255,
        ),
        (
            "a clipped layer",
            vec![
                Layer {
                    alpha: 0,
                    ..base.clone()
                },
                Layer::grey([0, 0, 20, 10], 100),
                Layer {
                    clipped: true,
                    ..white.clone()
                },
            ],
            [1.0, f64::NAN],
            0,
        ),
        (
            "a layer clipped to a hidden one",
            vec![
                base.clone(),
                Layer {
                    hidden: true,
                    ..base.clone()
                },
                Layer {
                    clipped: true,
                    ..white.clone()
                },
            ],
            [0.0, 0.0],
            255,
        ),
    ];
    for (name, layers, share, outside) in cases {
        let file = psd(&layers);
        let (channels, data) = flat(&file, InputFormat::Psd, None).unwrap();
        assert_eq!(channels, 4, "{name}");
        let graph = rendered(layered(&file, None).unwrap());
        for (x, share) in [3, 15].into_iter().zip(share) {
            let px = &data[(3 * 20 + x) * 4..][..4];
            if share.is_nan() {
                assert_eq!((px[3], alpha(&graph, x, 3)), (outside, 0.0), "{name} {x}");
                continue;
            }
            let code = (100.0 + share * 155.0).round() as u8;
            assert_eq!((px[0], px[3]), (code, 255), "{name} flat {x}");
            let want = light(100.0) + share * (1.0 - light(100.0));
            let (got, a) = sample(&graph, x, 3);
            assert!(
                (got - want).abs() < 2e-3 && a == 1.0,
                "{name} graph {x}: {got} {want}"
            );
        }
    }
}

/// Multiply is of the encoded codes: 200 over 100 is 100 × 200 / 255, and
/// 100 at opacity 128 over 200 is 200 × 127 / 255 + 128 × 100 × 200 / 255²,
/// that is 139.
#[test]
fn a_psd_multiplies_codes() {
    for (under, over, opacity, code, linear) in [
        (100, 200, 255, 78, 100.0 * 200.0 / 255.0),
        (200, 100, 128, 139, f64::NAN),
    ] {
        let top = Layer {
            blend: *b"mul ",
            opacity,
            ..Layer::grey(FULL, over)
        };
        let file = psd(&[Layer::grey(FULL, under), top]);
        assert_eq!(
            flat(&file, InputFormat::Psd, None).unwrap().1[..4],
            [code, code, code, 255],
            "opacity {opacity}"
        );
        // At part opacity the graph mixes light, not codes.
        if !linear.is_nan() {
            let (got, _) = sample(&rendered(layered(&file, None).unwrap()), 3, 3);
            assert!((got - light(linear)).abs() < 2e-3, "{got}");
        }
    }
}

#[test]
fn a_psd_and_a_psb_keep_every_sample_raw_or_packed() {
    let rgba = vec![
        [10, 20, 30, 255],
        [40, 50, 60, 255],
        [70, 80, 90, 128],
        [1, 2, 3, 0],
    ];
    let layer = Layer {
        pixels: Some(rgba.clone()),
        ..Layer::grey([0, 0, 2, 2], 0)
    };
    // Red, green and blue of a file of its merged image alone.
    let planes: Vec<Vec<u8>> = (0..3)
        .map(|k| (0..400).map(|i| (i % 7) as u8 * 30 + k).collect())
        .collect();
    let merged: Vec<u8> = (0..400)
        .flat_map(|i| [planes[0][i], planes[1][i], planes[2][i]])
        .collect();
    for (name, psb, compression) in [
        ("PSD raw", false, 0),
        ("PSD packed", false, 1),
        ("PSB raw", true, 0),
        ("PSB packed", true, 1),
    ] {
        let form = Form {
            psb,
            compression,
            ..RAW
        };
        let file = psd_file(std::slice::from_ref(&layer), None, None, form);
        let (channels, data) = flat(&file, InputFormat::Psd, None).unwrap();
        assert_eq!(channels, 4, "{name}");
        // A pixel of alpha 0 adds nothing to a clear canvas.
        for (i, at) in [0, 1, 20, 21].into_iter().enumerate() {
            let want = if rgba[i][3] == 0 { [0; 4] } else { rgba[i] };
            assert_eq!(data[at * 4..][..4], want, "{name} pixel {i}");
        }
        assert_eq!(data[2 * 4..][..4], [0; 4], "{name} outside the layer");

        let file = psd_file(&[], None, Some(&planes), form);
        let (channels, data) = flat(&file, InputFormat::Psd, None).unwrap();
        assert_eq!((channels, data), (3, merged.clone()), "{name} merged");
    }
}

#[test]
fn probe_reports_the_psd_header_and_its_profile() {
    for (name, layers, psb, channels) in [
        ("layered", vec![Layer::grey(FULL, 9)], false, 4),
        ("merged alone", vec![], false, 3),
        ("PSB", vec![Layer::grey(FULL, 9)], true, 4),
    ] {
        let form = Form { psb, ..RAW };
        let file = psd_file(&layers, Some(b"fake-icc-profile"), None, form);
        let bytes = file.len() as u64;
        let info = probe(Source::Bytes(file)).unwrap();
        assert_eq!(
            (info.format.as_str(), info.input, info.depth, info.has_icc),
            ("psd", InputFormat::Psd, Depth::Eight, true),
            "{name}"
        );
        assert_eq!(
            (info.width, info.height, info.channels, info.bytes),
            (20, 20, channels, bytes),
            "{name}"
        );
    }
}

#[test]
fn a_broken_psd_is_refused_by_its_kind() {
    let file = psd(&[Layer::grey(FULL, 9)]);
    // Where the layer section ends and the black merged image starts.
    let layers_end = file.len() - (2 + 3 * 400);
    let with = |at: usize, bytes: &[u8]| {
        let mut f = file.clone();
        f[at..at + bytes.len()].copy_from_slice(bytes);
        f
    };
    let odd = Layer {
        blend: *b"zzzz",
        ..Layer::grey(FULL, 9)
    };
    for (name, file, says) in [
        ("cut in the header", file[..10].to_vec(), ""),
        ("cut in the records", file[..60].to_vec(), ""),
        ("cut in the planes", file[..layers_end - 1].to_vec(), ""),
        ("version 3", with(4, &3u16.to_be_bytes()), "version 3"),
        ("an unknown blend key", psd(&[odd]), "zzzz"),
    ] {
        match flat(&file, InputFormat::Psd, None) {
            Err(PixlError::Decode { detail, .. }) => {
                assert!(detail.contains(says), "{name}: {detail}")
            }
            other => panic!("{name}: {other:?}"),
        }
    }
    assert!(matches!(
        flat(&with(0, b"XXXX"), InputFormat::Psd, None),
        Err(PixlError::FormatMismatch { .. })
    ));
}

/// A half pass-through group over a half layer mixes, it does not add: alpha
/// stays the backdrop's where the group adds nothing to it.
#[test]
fn a_pass_through_group_mixes_alpha() {
    let half = Layer {
        alpha: 128,
        ..Layer::grey(FULL, 100)
    };
    let clear = Layer {
        alpha: 0,
        ..Layer::grey(FULL, 255)
    };
    let dim = Layer {
        opacity: 128,
        ..Layer::grey(FULL, 0)
    };
    let mut layers = vec![half];
    layers.extend(Layer::group(vec![clear], dim, true));
    let file = psd(&layers);
    let (_, data) = flat(&file, InputFormat::Psd, None).unwrap();
    assert_eq!(data[..4], [100, 100, 100, 128]);
    let (got, a) = sample(&rendered(layered(&file, None).unwrap()), 3, 3);
    assert!((a - 128.0 / 255.0).abs() < 1e-5, "{a}");
    assert!((got - light(100.0)).abs() < 2e-3, "{got}");
}

/// A layer smaller than the document leaves the rest of the canvas clear.
#[test]
fn a_psd_graph_is_its_canvas() {
    let file = psd(&[Layer::grey([5, 5, 15, 15], 255)]);
    let i = rendered(layered(&file, None).unwrap());
    assert_eq!(
        (i.rect.x, i.rect.y, i.rect.width, i.rect.height),
        (0, 0, 20, 20)
    );
    assert_eq!((alpha(&i, 2, 2), alpha(&i, 7, 7)), (0.0, 1.0));
}

/// Groups nest 16 deep and no further.
#[test]
fn a_psd_group_depth_is_bounded() {
    let nested = |depth: usize| {
        (0..depth).fold(vec![Layer::grey(FULL, 255)], |inner, _| {
            Layer::group(inner, Layer::grey(FULL, 0), false)
        })
    };
    let deepest = psd(&nested(16));
    assert_eq!(
        sample(&rendered(layered(&deepest, None).unwrap()), 3, 3).1,
        1.0
    );
    assert_eq!(
        flat(&deepest, InputFormat::Psd, None).unwrap().1[..4],
        [255; 4]
    );
    let past = psd(&nested(17));
    for error in [
        layered(&past, None).err(),
        flat(&past, InputFormat::Psd, None).err(),
    ] {
        assert!(
            matches!(&error, Some(PixlError::InvalidRequest { field, .. }) if field.ends_with("data")),
            "{error:?}"
        );
    }
}

/// What is held at once counts together: the graph's layers, the flat
/// reader's group canvases, and a mask's own rectangle.
#[test]
fn a_psd_is_held_to_max_pixels() {
    let cap = |pictures: u64| {
        Some(Limits {
            max_pixels: 400 * pictures,
            max_side: 30_000,
        })
    };
    let too_large =
        |e: Option<PixlError>| assert!(matches!(e, Some(PixlError::TooLarge { .. })), "{e:?}");

    // The canvas and three layers.
    let three = psd(&vec![Layer::grey(FULL, 255); 3]);
    too_large(layered(&three, cap(3)).err());
    assert!(layered(&three, cap(4)).is_ok());
    assert!(flat(&three, InputFormat::Psd, cap(1)).is_ok());

    // The root and two group canvases.
    let inner = Layer::group(vec![Layer::grey(FULL, 255)], Layer::grey(FULL, 0), false);
    let two = psd(&Layer::group(inner, Layer::grey(FULL, 0), false));
    too_large(flat(&two, InputFormat::Psd, cap(2)).err());
    assert!(flat(&two, InputFormat::Psd, cap(3)).is_ok());

    let wide = psd(&[Layer {
        mask: Some(([0, 0, 30, 40], 255, 0)),
        ..Layer::grey(FULL, 255)
    }]);
    too_large(flat(&wide, InputFormat::Psd, cap(2)).err());
    too_large(layered(&wide, cap(2)).err());
}

/// The flat reader refuses an adjustment by name, and both say what a record
/// states that they do not apply.
#[test]
fn a_psd_says_what_is_not_applied() {
    let invert = Layer {
        blocks: vec![(*b"nvrt", Vec::new())],
        ..Layer::grey([0; 4], 0)
    };
    let error = flat(
        &psd(&[Layer::grey(FULL, 100), invert]),
        InputFormat::Psd,
        None,
    )
    .err();
    assert!(
        matches!(&error, Some(PixlError::Unsupported { operation, .. }) if operation == "psd adjustment layer"),
        "{error:?}"
    );
    let filled = Layer {
        blocks: vec![(*b"iOpa", vec![0; 4]), (*b"lfx2", vec![0; 4])],
        ..Layer::grey(FULL, 100)
    };
    let notes = layered(&psd(&[filled]), None).unwrap().notes;
    assert_eq!(
        notes,
        ["layer 0: not applied: layer effects that cannot be read"]
    );
}

/// Each adjustment over grey 100: what it makes of the code, or of the light.
#[test]
fn a_psd_adjustment_does_what_its_block_states() {
    let words = |v: &[i16]| v.iter().flat_map(|w| w.to_be_bytes()).collect::<Vec<u8>>();
    let exposure = [
        words(&[1]),
        [1.0f32, 0.0, 1.0].map(f32::to_be_bytes).concat(),
    ]
    .concat();
    // Black to white, reversed: the map of code v is 255 − v.
    let mut gradient = vec![0, 1, 1, 0, 0, 0, 0, 0, 0, 2];
    for (position, level) in [(0u32, 0u16), (4096, 65535)] {
        gradient.extend(position.to_be_bytes());
        gradient.extend(50u32.to_be_bytes());
        // The mode, the colour and its fourth word, and padding.
        gradient.extend([0, 0]);
        gradient.extend([level, level, level, 0, 0].map(u16::to_be_bytes).concat());
    }
    // Levels on the composite alone: 50..150 to 0..255.
    let levels = words(&[
        2, 50, 150, 0, 255, 100, 0, 255, 0, 255, 100, 0, 255, 0, 255, 100, 0, 255, 0, 255, 100,
    ]);
    let cases: [(&[u8; 4], Vec<u8>, f64); 7] = [
        (b"nvrt", Vec::new(), light(155.0)),
        // floor(100/255 × 4) / 3.
        (b"post", words(&[4, 0]), light(85.0)),
        (b"grdm", gradient, light(155.0)),
        (b"levl", levels, light(127.5)),
        (b"thrs", words(&[50, 0]), 1.0),
        (b"expA", exposure, 2.0 * light(100.0)),
        // Monochrome: half of red and a tenth added.
        (b"mixr", words(&[1, 1, 50, 0, 0, 0, 10]), light(75.5)),
    ];
    for (key, data, want) in cases {
        let adjustment = Layer {
            blocks: vec![(*key, data)],
            ..Layer::grey([0; 4], 0)
        };
        let file = psd(&[Layer::grey(FULL, 100), adjustment]);
        let (got, _) = sample(&rendered(layered(&file, None).unwrap()), 3, 3);
        assert!((got - want).abs() < 2e-3, "{key:?}: {got} {want}");
    }
}

/// A greyscale file keeps grey samples beside its grey profile, flat and as
/// a graph.
#[test]
fn a_grey_psd_keeps_its_profile() {
    let white = lcms2::CIExyY {
        x: 0.3457,
        y: 0.3585,
        Y: 1.0,
    };
    let gamma = lcms2::ToneCurve::new(2.0);
    let icc = lcms2::Profile::new_gray(&white, &gamma)
        .unwrap()
        .icc()
        .unwrap();
    let mut layer = Layer::grey(FULL, 128);
    layer.colour_channels = 1;
    let file = psd_file(&[layer], Some(&icc), None, RAW);
    let (channels, data) = flat(&file, InputFormat::Psd, None).unwrap();
    assert_eq!((channels, &data[..2]), (2, &[128u8, 255][..]));
    let read = graph_from_psd(
        &file,
        &SourceColour::Embedded,
        &ColourSpaceRef::Srgb,
        None,
        Uid(1),
    )
    .unwrap();
    let (got, a) = sample(&rendered(read), 3, 3);
    let want = (128.0f64 / 255.0).powi(2);
    assert!((got - want).abs() < 2e-3 && a == 1.0, "{got} {want}");
}

/// One page of a TIFF: 8-bit grey or RGB(A), every pixel `px`.
struct Page {
    size: u32,
    px: &'static [u8],
    reduced: bool,
}

fn tiff_of(pages: &[Page]) -> Vec<u8> {
    use tiff::encoder::{TiffEncoder, colortype};
    use tiff::tags::Tag;
    let mut out = std::io::Cursor::new(Vec::new());
    let mut file = TiffEncoder::new(&mut out).unwrap();
    for page in pages {
        let data = page.px.repeat((page.size * page.size) as usize);
        macro_rules! write {
            ($kind:ty) => {{
                let mut image = file.new_image::<$kind>(page.size, page.size).unwrap();
                if page.reduced {
                    image
                        .encoder()
                        .write_tag(Tag::NewSubfileType, 1u32)
                        .unwrap();
                }
                if page.px.len() == 4 {
                    image
                        .encoder()
                        .write_tag(Tag::ExtraSamples, &[2u16][..])
                        .unwrap();
                }
                image.write_data(&data).unwrap();
            }};
        }
        match page.px.len() {
            1 => write!(colortype::Gray8),
            3 => write!(colortype::RGB8),
            _ => write!(colortype::RGBA8),
        }
    }
    out.into_inner()
}

/// A multipage TIFF: a grey page under a colour one, a half page mixed in
/// light over it, a thumbnail left out, and the pages counted together.
#[test]
fn a_tiff_reads_its_pages_as_layers() {
    let file = tiff_of(&[
        Page {
            size: 20,
            px: &[100],
            reduced: false,
        },
        Page {
            size: 2,
            px: &[0, 0, 0],
            reduced: true,
        },
        Page {
            size: 10,
            px: &[255, 255, 255, 128],
            reduced: false,
        },
    ]);
    let read = graph_from_tiff(&file, &srgb(), None, Uid(1)).unwrap();
    assert_eq!(
        read.notes[0],
        "directory 1 is a reduced-resolution copy: left out"
    );
    let i = rendered(read);
    let t = 128.0 / 255.0;
    for (x, want) in [
        (3, light(100.0) + t * (1.0 - light(100.0))),
        (15, light(100.0)),
    ] {
        let (got, a) = sample(&i, x, 3);
        assert!((got - want).abs() < 2e-3 && a == 1.0, "{x}: {got} {want}");
    }
    let (channels, data) = flat(&file, InputFormat::Tiff, None).unwrap();
    assert_eq!((channels, data[(3 * 20 + 15) * 4]), (4, 100));
    // 400 + 100 pixels of pages and 400 of canvas.
    let cap = |max_pixels| {
        Some(Limits {
            max_pixels,
            max_side: 20,
        })
    };
    let error = flat(&file, InputFormat::Tiff, cap(800)).err();
    assert!(
        matches!(error, Some(PixlError::TooLarge { .. })),
        "{error:?}"
    );
    let error = graph_from_tiff(&file, &srgb(), cap(450).as_ref(), Uid(1)).err();
    assert!(
        matches!(error, Some(PixlError::TooLarge { .. })),
        "{error:?}"
    );
}

/// White clipped to a half opaque black layer on the left: it hides the black
/// where it lies, keeps the black's alpha, and shows nowhere else.
#[test]
fn a_psd_layer_keeps_to_the_one_it_is_clipped_to() {
    let file = psd(&[
        Layer {
            alpha: 128,
            ..Layer::grey([0, 0, 20, 10], 0)
        },
        Layer {
            clipped: true,
            ..Layer::grey([0, 0, 10, 20], 255)
        },
    ]);
    let read = layered(&file, None).unwrap();
    assert_eq!(read.notes, Vec::<String>::new());
    let i = rendered(read);
    let half = 128.0 / 255.0;
    for (x, y, want, white) in [(3, 3, half, 1.0), (3, 15, half, 0.0), (15, 3, 0.0, 0.0)] {
        assert!((alpha(&i, x, y) - want).abs() < 1e-5, "({x}, {y})");
        let light = i.rgb.cpu().unwrap()[(y * 20 + x) * 3];
        assert!(want == 0.0 || (light - white).abs() < 1e-4, "({x}, {y})");
    }
}

/// A GIF's data blocks with a literal per pixel: 9-bit codes, cleared before
/// the table grows past them.
fn lzw(pixels: &[u8]) -> Vec<u8> {
    let codes = pixels
        .chunks(100)
        .flat_map(|run| std::iter::once(256u32).chain(run.iter().map(|&p| u32::from(p))))
        .chain([257]);
    let (mut bytes, mut held, mut bits) = (Vec::new(), 0u32, 0);
    for code in codes {
        held |= code << bits;
        bits += 9;
        while bits >= 8 {
            bytes.push(held as u8);
            held >>= 8;
            bits -= 8;
        }
    }
    bytes.push(held as u8);
    let mut out = vec![8];
    for block in bytes.chunks(255) {
        out.push(block.len() as u8);
        out.extend(block);
    }
    out.push(0);
    out
}

/// Three frames of a 20 × 20 GIF: a full grey one kept (disposal 1), a white
/// interlaced square cleared after it (2) with no delay, and a square with a
/// transparent half, put back after it (3).
#[test]
fn a_gif_plays_its_frames() {
    let mut file = b"GIF89a".to_vec();
    file.extend([20, 0, 20, 0, 0xF7, 0, 0]);
    // Index i is the grey i.
    file.extend((0..=255u8).flat_map(|i| [i, i, i]));
    let mut frame = |disposal: u8, delay: u8, at: u8, size: u8, packed: u8, pixels: &[u8]| {
        file.extend([0x21, 0xF9, 4, disposal << 2 | 1, delay, 0, 7, 0]);
        file.extend([0x2C, at, 0, at, 0, size, 0, size, 0, packed]);
        file.extend(lzw(pixels));
    };
    frame(1, 10, 0, 20, 0, &[100; 400]);
    // Interlaced rows of 10 arrive as 0, 8, 4, 2, 6, 1, 3, 5, 7, 9: the top
    // row white, the rest 200.
    let mut rows = [200u8; 100];
    rows[..10].fill(255);
    frame(2, 0, 0, 10, 0x40, &rows);
    let mut half = [50u8; 100];
    for row in half.chunks_mut(10) {
        row[5..].fill(7);
    }
    frame(3, 20, 10, 10, 0, &half);
    file.push(0x3B);

    let zero = Time::new(1, 2).unwrap();
    let read = graph_from_gif(&file, &srgb(), zero, None, Uid(1)).unwrap();
    assert_eq!(read.duration, Time::new(4, 5).unwrap());
    assert_eq!(read.content.notes.len(), 1);
    let resources = Resources {
        stills: read.content.stills.into_iter().collect(),
        ..Resources::empty()
    };
    // The middle of each clip, and the codes at (3, 0), (3, 3), (12, 12) and
    // (17, 12); a cleared pixel is `None`.
    let frames = [
        (
            Time::new(1, 20).unwrap(),
            [Some(100), Some(100), Some(100), Some(100)],
        ),
        (
            Time::new(7, 20).unwrap(),
            [Some(255), Some(200), Some(100), Some(100)],
        ),
        (Time::new(7, 10).unwrap(), [None, None, Some(50), Some(100)]),
    ];
    for (at, want) in frames {
        let i = output("image", read.content.graph.clone(), resources.clone(), at);
        for ((x, y), want) in [(3, 0), (3, 3), (12, 12), (17, 12)].into_iter().zip(want) {
            let (got, a) = sample(&i, x, y);
            match want {
                Some(code) => assert!(
                    (got - light(f64::from(code))).abs() < 2e-3 && a == 1.0,
                    "{at:?} ({x}, {y}): {got}"
                ),
                None => assert_eq!(a, 0.0, "{at:?} ({x}, {y})"),
            }
        }
    }
}

// ── Descriptors, as layer effects and fill layers are written ────────────────

/// A key or class id: four characters after a zero, else a length.
fn id(s: &str) -> Vec<u8> {
    let n = if s.len() == 4 { 0 } else { s.len() as u32 };
    [&n.to_be_bytes()[..], s.as_bytes()].concat()
}

fn descriptor(class: &str, items: &[(&str, Vec<u8>)]) -> Vec<u8> {
    let mut out = 0u32.to_be_bytes().to_vec();
    out.extend(id(class));
    out.extend((items.len() as u32).to_be_bytes());
    for (key, value) in items {
        out.extend(id(key));
        out.extend(value);
    }
    out
}

fn object(class: &str, items: &[(&str, Vec<u8>)]) -> Vec<u8> {
    [b"Objc".to_vec(), descriptor(class, items)].concat()
}

fn number(v: f64) -> Vec<u8> {
    [&b"UntF#Pnt"[..], &v.to_be_bytes()].concat()
}

fn yes() -> Vec<u8> {
    [&b"bool"[..], &[1]].concat()
}

fn word(v: &str) -> Vec<u8> {
    [b"enum".to_vec(), id("type"), id(v)].concat()
}

fn grey_colour(v: f64) -> Vec<u8> {
    object(
        "RGBC",
        &[
            ("Rd  ", number(v)),
            ("Grn ", number(v)),
            ("Bl  ", number(v)),
        ],
    )
}

/// An `lfx2` block of one effect.
fn effect(key: &str, items: &[(&str, Vec<u8>)]) -> ([u8; 4], Vec<u8>) {
    let root = descriptor("null", &[(key, object(key, items))]);
    let data = [&[0u8, 0, 0, 0, 0, 0, 0, 16][..], &root].concat();
    (*b"lfx2", data)
}

/// A fill layer's block.
fn fill_block(key: &[u8; 4], items: &[(&str, Vec<u8>)]) -> ([u8; 4], Vec<u8>) {
    let data = [&16u32.to_be_bytes()[..], &descriptor("null", items)].concat();
    (*key, data)
}

/// A `vmsk` block: the rectangle over `x` and `y` (fractions of the canvas),
/// its knots as 8.24 fixed point, vertical first.
fn vector_mask(x: [f64; 2], y: [f64; 2]) -> ([u8; 4], Vec<u8>) {
    let mut data = [3u32.to_be_bytes(), 0u32.to_be_bytes()].concat();
    let mut record = |selector: u16, body: &[u8]| {
        data.extend(selector.to_be_bytes());
        data.extend(body);
        data.extend(vec![0; 24 - body.len()]);
    };
    record(6, &[]);
    record(0, &[0, 4, 0, 1]);
    for (x, y) in [(x[0], y[0]), (x[1], y[0]), (x[1], y[1]), (x[0], y[1])] {
        let fixed = |v: f64| ((v * f64::from(1 << 24)) as i32).to_be_bytes();
        let point = [fixed(y), fixed(x)].concat();
        record(1, &[&point[..], &point, &point].concat());
    }
    (*b"vmsk", data)
}

/// What the graph of `layers` over grey 100 shows.
fn over_grey(layers: Vec<Layer>) -> Arc<ImageValue> {
    let all: Vec<Layer> = std::iter::once(Layer::grey(FULL, 100))
        .chain(layers)
        .collect();
    rendered(layered(&psd(&all), None).unwrap())
}

fn near(i: &ImageValue, at: [usize; 2], want: f64, name: &str) {
    let (got, _) = sample(i, at[0], at[1]);
    assert!((got - want).abs() < 2e-3, "{name} {at:?}: {got} {want}");
}

/// A 16-bit file holds `v × 257` and a 32-bit one linear floats, both in the
/// `Lr16` or `Lr32` block: the flat decode refuses to composite them.
#[test]
fn a_psd_reads_deep_layers() {
    for (name, depth, psb, compression, space, want) in [
        ("16 raw", 16, false, 0, ColourSpaceRef::Srgb, light(100.0)),
        (
            "16 packed PSB",
            16,
            true,
            1,
            ColourSpaceRef::Srgb,
            light(100.0),
        ),
        (
            "32 raw",
            32,
            false,
            0,
            ColourSpaceRef::LinearSrgb,
            100.0 / 255.0,
        ),
        (
            "32 packed",
            32,
            false,
            1,
            ColourSpaceRef::LinearSrgb,
            100.0 / 255.0,
        ),
    ] {
        let form = Form {
            psb,
            compression,
            depth,
        };
        let file = psd_file(&[Layer::grey(FULL, 100)], None, None, form);
        let read = graph_from_psd(
            &file,
            &SourceColour::Stated { space },
            &ColourSpaceRef::Srgb,
            None,
            Uid(1),
        )
        .unwrap();
        near(&rendered(read), [3, 3], want, name);
        assert!(
            matches!(
                flat(&file, InputFormat::Psd, None),
                Err(PixlError::Unsupported { .. })
            ),
            "{name}"
        );
    }
}

/// CMYK is stored inverted and goes through the file's profile, else the
/// caller's; the expected value is Little CMS's own transform of the inks.
#[test]
fn a_cmyk_psd_goes_through_a_cmyk_profile() {
    let cmyk = cmyk::cmyk_profile();
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/docs/pixlrgb/PixlRGB-linear.icc"
    );
    let transform: lcms2::Transform<[f32; 4], [f32; 3]> = lcms2::Transform::new_flags(
        &lcms2::Profile::new_icc(&cmyk).unwrap(),
        lcms2::PixelFormat::CMYK_FLT,
        &lcms2::Profile::new_icc(&std::fs::read(path).unwrap()).unwrap(),
        lcms2::PixelFormat::RGB_FLT,
        lcms2::Intent::Perceptual,
        lcms2::Flags::BLACKPOINT_COMPENSATION,
    )
    .unwrap();
    // Every stored channel 100: each ink 155 / 255.
    let ink = 100.0 * (1.0 - 100.0 / 255.0);
    let mut want = [[0.0f32; 3]];
    transform.transform_pixels(&[[ink; 4]], &mut want);
    let layer = Layer {
        colour_channels: 4,
        ..Layer::grey(FULL, 100)
    };
    let layers = std::slice::from_ref(&layer);
    let own = psd_file(layers, Some(&cmyk), None, RAW);
    let bare = psd_file(layers, None, None, RAW);
    let stated = SourceColour::Stated {
        space: ColourSpaceRef::Icc(cmyk.clone()),
    };
    for (name, file, colour) in [
        ("the file's profile", &own, SourceColour::Embedded),
        ("the caller's", &bare, stated),
    ] {
        let read = graph_from_psd(file, &colour, &ColourSpaceRef::Srgb, None, Uid(1)).unwrap();
        near(&rendered(read), [3, 3], f64::from(want[0][0]), name);
    }
    let refused = layered(&bare, None).err();
    assert!(
        matches!(&refused, Some(PixlError::InvalidRequest { field, .. }) if field == "colour"),
        "{refused:?}"
    );
}

/// A merged Lab file: L 100 with neutral a and b is white, L 0 black.
#[test]
fn a_lab_psd_is_read_against_its_white() {
    for (l, want) in [(255u8, 1.0), (0, 0.0)] {
        let planes = [vec![l; 400], vec![128; 400], vec![128; 400]];
        let mut file = psd_file(&[], None, Some(&planes), RAW);
        file[24..26].copy_from_slice(&9u16.to_be_bytes());
        near(
            &rendered(layered(&file, None).unwrap()),
            [3, 3],
            want,
            "Lab",
        );
    }
}

/// Fill opacity thins the layer's own paint and leaves its effects: with no
/// fill, a half black overlay alone darkens the grey under it by half.
#[test]
fn a_psd_fill_opacity_leaves_the_effects() {
    let half_fill = Layer {
        blocks: vec![(*b"iOpa", vec![128, 0, 0, 0])],
        ..Layer::grey(FULL, 255)
    };
    let share = 128.0 / 255.0;
    let want = light(100.0) + share * (1.0 - light(100.0));
    near(&over_grey(vec![half_fill]), [3, 3], want, "fill alone");

    let overlaid = Layer {
        blocks: vec![
            (*b"iOpa", vec![0; 4]),
            effect(
                "SoFi",
                &[
                    ("enab", yes()),
                    ("Md  ", word("Nrml")),
                    ("Opct", number(50.0)),
                    ("Clr ", grey_colour(0.0)),
                ],
            ),
        ],
        ..Layer::grey(FULL, 255)
    };
    near(
        &over_grey(vec![overlaid]),
        [3, 3],
        light(100.0) / 2.0,
        "overlay",
    );
}

/// A drop shadow lit from 90 degrees (above) falls `distance` pixels down.
#[test]
fn a_psd_drop_shadow_falls_away_from_the_light() {
    let shadowed = Layer {
        blocks: vec![effect(
            "DrSh",
            &[
                ("enab", yes()),
                ("Md  ", word("Nrml")),
                ("Opct", number(100.0)),
                ("Clr ", grey_colour(0.0)),
                ("lagl", number(90.0)),
                ("Dstn", number(6.0)),
                ("blur", number(0.0)),
            ],
        )],
        ..Layer::grey([4, 4, 10, 10], 255)
    };
    let i = over_grey(vec![shadowed]);
    for (at, want) in [([7, 13], 0.0), ([7, 2], light(100.0)), ([7, 7], 1.0)] {
        near(&i, at, want, "shadow");
    }
}

/// A vector mask over the left half, and a raster mask thinned to its density:
/// where the mask is 0 the layer still shows `1 − density`.
#[test]
fn a_psd_masks_by_path_and_by_density() {
    let pathed = Layer {
        blocks: vec![vector_mask([0.0, 0.5], [0.0, 1.0])],
        ..Layer::grey(FULL, 255)
    };
    let i = over_grey(vec![pathed]);
    near(&i, [3, 3], 1.0, "inside the path");
    near(&i, [15, 3], light(100.0), "outside the path");

    let thinned = Layer {
        mask: Some(([0, 0, 20, 10], 255, 0)),
        density: Some(128),
        ..Layer::grey(FULL, 255)
    };
    let i = over_grey(vec![thinned]);
    let share = 1.0 - 128.0 / 255.0;
    near(&i, [3, 3], 1.0, "inside the mask");
    near(
        &i,
        [15, 3],
        light(100.0) + share * (1.0 - light(100.0)),
        "outside the mask",
    );
}

/// Blend If by this layer's values and by those below, on the composite grey.
#[test]
fn a_psd_blend_if_hides_by_value() {
    let halves = |left: u8, right: u8| Layer {
        pixels: Some(
            (0..400)
                .map(|i| {
                    let v = if i % 20 < 10 { left } else { right };
                    [v, v, v, 255]
                })
                .collect(),
        ),
        ..Layer::grey(FULL, 0)
    };
    // This layer: nothing darker than 100.
    let this = Layer {
        ranges: vec![100, 100, 255, 255, 0, 0, 255, 255],
        ..halves(50, 200)
    };
    let i = over_grey(vec![this]);
    near(&i, [3, 3], light(100.0), "the dark half is hidden");
    near(&i, [15, 3], light(200.0), "the light half shows");
    // Underlying: nothing where what is below is lighter than 100.
    let under = Layer {
        ranges: vec![0, 0, 255, 255, 0, 0, 100, 100],
        ..Layer::grey(FULL, 255)
    };
    let i = over_grey(vec![halves(50, 200), under]);
    near(&i, [3, 3], 1.0, "over the dark half");
    near(&i, [15, 3], light(200.0), "over the light half");
}

/// A fill layer has no pixels: a solid colour, and a gradient whose light runs
/// from black to white across the canvas.
#[test]
fn a_psd_fill_layer_is_its_settings() {
    let solid = Layer {
        blocks: vec![fill_block(b"SoCo", &[("Clr ", grey_colour(200.0))])],
        ..Layer::grey([0; 4], 0)
    };
    near(&over_grey(vec![solid]), [3, 3], light(200.0), "solid");

    let stop = |v: f64, at: f64| object("Clrt", &[("Clr ", grey_colour(v)), ("Lctn", number(at))]);
    let stops = [
        &b"VlLs"[..],
        &2u32.to_be_bytes(),
        &stop(0.0, 0.0),
        &stop(255.0, 4096.0),
    ]
    .concat();
    let gradient = Layer {
        blocks: vec![fill_block(
            b"GdFl",
            &[
                ("Grad", object("Grdn", &[("Clrs", stops)])),
                ("Type", word("Lnr ")),
                ("Angl", number(0.0)),
            ],
        )],
        ..Layer::grey([0; 4], 0)
    };
    let i = over_grey(vec![gradient]);
    for x in [3, 15] {
        near(&i, [x, 3], (x as f64 + 0.5) / 20.0, "gradient");
    }
}

/// A knockout layer with no fill cuts its shape out to transparency.
#[test]
fn a_psd_knockout_cuts_to_transparency() {
    let hole = Layer {
        blocks: vec![(*b"knko", vec![1, 0, 0, 0]), (*b"iOpa", vec![0; 4])],
        ..Layer::grey([0, 0, 20, 10], 255)
    };
    let i = over_grey(vec![hole]);
    assert_eq!((alpha(&i, 3, 3), alpha(&i, 15, 3)), (0.0, 1.0));
}
