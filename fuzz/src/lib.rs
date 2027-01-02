//! What every fuzz target shares: a file's bytes through `probe` and then
//! through a small `convert`, held to a size cap so a forged header is
//! refused from the header (Pass 58) instead of asking for gigabytes.
//!
//! A target only looks for crashes and sanitizer reports: every `Err` is a
//! correct answer to a damaged file, so results are ignored.

use pixl_engine::graph::lower::layered_files::LayeredGraph;
use pixl_engine::graph::{render, Placement, RenderRequest, RenderSpan, Resources};
use pixl_engine::{
    convert, probe, ColourPolicy, ColourSpaceRef, ConvertRequest, Depth, Dither, Encode, GainMapMode,
    HdrLimit, HdrWorking, InputFormat, Limits, MetadataPolicy, PixelSpec, PngCompression,
    PngFilter, Rational, Resampler, Resize, Sink, Source, Threads, Time,
};

/// The largest picture a target decodes: 4 MP, 4096 a side. Past it the
/// engine refuses from the header, which is itself a path worth fuzzing.
pub const LIMITS: Limits = Limits {
    max_pixels: 4 * 1024 * 1024,
    max_side: 4096,
};

/// The threads a target's pixel work takes. Two, so the runs' seams are
/// exercised without a container's cores all going to one input.
pub const THREADS: u32 = 2;

/// A request reading `data` as `input` into a fast PNG in memory, with
/// every metadata block carried (so each block's writer sees what the
/// reader made of it), under [`LIMITS`].
pub fn request(data: &[u8], input: InputFormat) -> ConvertRequest {
    ConvertRequest {
        source: Source::Bytes(data.to_vec()),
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
        colour: ColourPolicy::Preserve,
        raw: None,
        upscaler: None,
        grade: None,
        dither: Dither::None,
        hdr: None,
        threads: THREADS,
        limits: Some(LIMITS),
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

/// A small uncompressed 8-bit RGB TIFF of `width` × `height` pixels, with
/// `data` as its samples and `icc` in tag 34675 when given. `None` only when
/// the in-memory encoder refuses its own layout.
pub fn tiff_rgb8(width: u32, height: u32, data: &[u8], icc: Option<&[u8]>) -> Option<Vec<u8>> {
    use tiff::encoder::TiffEncoder;
    use tiff::tags::Tag;
    let mut out = std::io::Cursor::new(Vec::new());
    let mut tiff = TiffEncoder::new(&mut out).ok()?;
    let mut dir = tiff.image_directory().ok()?;
    let offset = u32::try_from(dir.write_data(data).ok()?).ok()?;
    dir.write_tag(Tag::ImageWidth, width).ok()?;
    dir.write_tag(Tag::ImageLength, height).ok()?;
    dir.write_tag(Tag::BitsPerSample, &[8u16, 8, 8][..]).ok()?;
    dir.write_tag(Tag::Compression, 1u16).ok()?;
    dir.write_tag(Tag::PhotometricInterpretation, 2u16).ok()?;
    dir.write_tag(Tag::StripOffsets, &[offset][..]).ok()?;
    dir.write_tag(Tag::SamplesPerPixel, 3u16).ok()?;
    dir.write_tag(Tag::RowsPerStrip, height).ok()?;
    let len = u32::try_from(data.len()).ok()?;
    dir.write_tag(Tag::StripByteCounts, &[len][..]).ok()?;
    dir.write_tag(Tag::PlanarConfiguration, 1u16).ok()?;
    if let Some(icc) = icc {
        let entry = dir
            .write_entry_bytes(tiff::tags::Type::UNDEFINED, icc)
            .ok()?;
        dir.extend_from(&tiff::Directory::from_iter([(
            Tag::from_u16_exhaustive(34675),
            entry,
        )]));
    }
    dir.finish().ok()?;
    Some(out.into_inner())
}

/// The HDR working description a gain map's applied rendition needs.
fn hdr() -> HdrWorking {
    HdrWorking {
        reference_white_nits: 203.0,
        peak_nits: 1000.0,
        limit: HdrLimit::Clip,
    }
}

/// Render a layered file's graph once, under [`LIMITS`].
pub fn render_layers(layers: LayeredGraph) {
    let resources = Resources {
        stills: layers.stills,
        plugins: Default::default(),
        frame_sources: Default::default(),
        audio_sources: Default::default(),
        files: Default::default(),
        model_sessions: Vec::new(),
        fonts: Default::default(),
        gpu_frames: Default::default(),
        meshes: Default::default(),
        pixels: Default::default(),
    };
    let _ = render(RenderRequest {
        graph: layers.graph.into(),
        outputs: vec!["image".into()],
        at: Time::ZERO,
        span: RenderSpan::Instant,
        roi: None,
        scale: Rational { num: 1, den: 1 },
        placement: Placement::Cpu,
        threads: Threads::Scoped(THREADS),
        limits: Some(LIMITS),
        cancel: None,
        cache: None,
        resources,
    });
}

/// `probe` the bytes, then convert them: once as stored, and, when the
/// file carries a gain map, once with the map applied (the ISO 21496-1,
/// hdrgm, MPF, `tmap` and Apple readers all run there), and once into
/// sRGB through Little CMS from whatever profile the file holds.
pub fn probe_and_convert(data: &[u8], input: InputFormat) {
    let info = match probe(Source::Bytes(data.to_vec())) {
        Ok(info) => info,
        // A file probe refuses is still handed to the decoder: the two
        // read headers separately, and the decoder must refuse it too.
        Err(_) => {
            let _ = convert(request(data, input));
            return;
        }
    };
    let gain_map = info.gain_map.is_some();
    let _ = convert(ConvertRequest {
        gain_map: gain_map.then_some(GainMapMode::Base),
        ..request(data, input)
    });
    if gain_map {
        let _ = convert(ConvertRequest {
            gain_map: Some(GainMapMode::Apply {
                headroom_stops: 2.0,
                signal: ColourSpaceRef::Rec2100Pq,
            }),
            hdr: Some(hdr()),
            pixel: PixelSpec {
                depth: Some(Depth::Sixteen),
                channels: None,
            },
            ..request(data, input)
        });
    } else if !info.transfer.is_hdr() {
        let _ = convert(ConvertRequest {
            colour: ColourPolicy::ConvertTo {
                to: ColourSpaceRef::Srgb,
                intent: pixl_engine::RenderingIntent::RelativeColorimetric,
                black_point_compensation: true,
                gamut: pixl_engine::ConvertGamut::Clip,
            },
            ..request(data, input)
        });
    }
}
