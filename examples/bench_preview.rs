//! Times the live preview a Lightroom-style host renders through the engine on
//! every slider move, at several thread counts.
//!
//! ```sh
//! cargo run --release --example bench_preview -- [raw file] [runs] [threads,threads,…] [out.jpg]
//! ```
//!
//! It builds the proxy the host would keep in memory — the RAW developed and
//! resized to 2048×1365, as a 16-bit TIFF — once, then converts that proxy
//! with a representative look: a linear stage (white balance 7000 K, +0.3
//! stops) and an sRGB stage (tone, vibrance, contrast 1.15 about 0.435),
//! `ConvertTo sRGB`, 8-bit JPEG out. Each thread count runs `runs` times and
//! prints the minimum and median wall time of the whole `convert` call plus
//! the colour stage (ingest → grade → egress) the report times on its own.
//! Every run's output is checked to be byte-identical to the first, and the
//! first is written to `out.jpg` when a path is given — so two builds of the
//! engine can be compared byte for byte.

use std::time::Instant;

use pixl_engine::*;

fn proxy(raw: &str, threads: u32) -> Result<Vec<u8>, PixlError> {
    let report = convert(ConvertRequest {
        source: Source::Path(raw.to_string()),
        sink: Sink::Bytes,
        input: InputFormat::Raw,
        resize: Resize::Exact {
            width: 2048,
            height: 1365,
        },
        resampler: Resampler::Lanczos3,
        pixel: PixelSpec {
            depth: Some(Depth::Sixteen),
            channels: None,
        },
        encode: Encode::Tiff {
            compression: TiffCompression::None,
        },
        metadata: MetadataPolicy::strip_all(),
        color: ColorPolicy::Preserve,
        raw: Some(RawMode::Develop {
            scaling: true,
            demosaic: true,
            white_balance: true,
            calibrate: true,
            srgb_gamma: true,
            crop: DngCrop::Best,
            resolution: RawResolution::Full,
            colour: CameraColour::Container,
            dng_opcodes: DngOpcodes::APPLY,
        }),
        upscaler: None,
        grade: None,
        dither: Dither::None,
        hdr: None,
        threads,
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
    })?;
    match report.written {
        Written::Bytes(b) => Ok(b),
        Written::File { path, .. } => Err(PixlError::invalid_public(
            "proxy",
            format!("unexpected file sink {path}"),
        )),
    }
}

fn look() -> Grade {
    Grade {
        layers: vec![GradeLayer {
            name: "look".into(),
            enabled: true,
            opacity: 1.0,
            mask: None,
            blend: Blend::NORMAL,
            stages: vec![
                GradeStage {
                    space: GradeSpace::LinearWorking,
                    ops: vec![
                        GradeOp::WhiteBalance(WhiteBalance {
                            temperature_kelvin: 7000.0,
                            tint: 0.0,
                        }),
                        GradeOp::Primary(Primary {
                            exposure: 0.3,
                            ..Primary::IDENTITY
                        }),
                    ],
                },
                GradeStage {
                    space: GradeSpace::Encoded {
                        space: ColorSpaceRef::Srgb,
                        intent: RenderingIntent::RelativeColorimetric,
                        black_point_compensation: false,
                    },
                    ops: vec![
                        GradeOp::Tone(Tone {
                            highlights: -0.4,
                            shadows: 0.3,
                            whites: 0.0,
                            blacks: -0.1,
                            smoothing: None,
                            base: None,
                        }),
                        GradeOp::Vibrance(Vibrance {
                            amount: 0.35,
                            skin_protection: 0.8,
                            smoothing: None,
                        }),
                        GradeOp::Primary(Primary {
                            contrast: 1.15,
                            contrast_pivot: 0.435,
                            ..Primary::IDENTITY
                        }),
                    ],
                },
            ],
        }],
    }
}

struct Preview {
    bytes: Vec<u8>,
    color_ms: f64,
    decode_ms: f64,
    encode_ms: f64,
}

fn preview(tiff: &[u8], threads: u32) -> Result<Preview, PixlError> {
    let report = convert(ConvertRequest {
        source: Source::Bytes(tiff.to_vec()),
        sink: Sink::Bytes,
        input: InputFormat::Tiff,
        resize: Resize::None,
        resampler: Resampler::Lanczos3,
        pixel: PixelSpec {
            depth: Some(Depth::Eight),
            channels: None,
        },
        encode: Encode::Jpeg {
            quality: 90,
            subsampling: Subsampling::Quarter,
            optimize: false,
            gain_map: None,
        },
        metadata: MetadataPolicy::strip_all(),
        color: ColorPolicy::ConvertTo {
            to: ColorSpaceRef::Srgb,
            intent: RenderingIntent::RelativeColorimetric,
            black_point_compensation: false,
            gamut: pixl_engine::ConvertGamut::Clip,
        },
        raw: None,
        upscaler: None,
        grade: Some(look()),
        dither: Dither::None,
        hdr: None,
        threads,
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
    })?;
    let bytes = match &report.written {
        Written::Bytes(b) => b.clone(),
        Written::File { path, .. } => {
            return Err(PixlError::invalid_public(
                "preview",
                format!("unexpected file sink {path}"),
            ));
        }
    };
    let micros = |kind: &str| -> f64 {
        report
            .render
            .nodes
            .iter()
            .filter(|n| n.kind == kind)
            .map(|n| n.micros)
            .sum::<u64>() as f64
            / 1000.0
    };
    Ok(Preview {
        bytes,
        color_ms: micros("GradeOps"),
        decode_ms: micros("DecodeFile"),
        encode_ms: micros("EncodeFile"),
    })
}

fn min_median(mut v: Vec<f64>) -> (f64, f64) {
    v.sort_by(f64::total_cmp);
    let median = if v.len() % 2 == 1 {
        v[v.len() / 2]
    } else {
        (v[v.len() / 2 - 1] + v[v.len() / 2]) / 2.0
    };
    (v[0], median)
}

fn main() -> Result<(), PixlError> {
    let args: Vec<String> = std::env::args().collect();
    let raw = args.get(1).cloned().unwrap_or_else(|| {
        concat!(env!("CARGO_MANIFEST_DIR"), "/tests/images/raw_test.CR2").to_string()
    });
    let runs: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(7);
    let counts: Vec<u32> = args
        .get(3)
        .map(|s| s.split(',').filter_map(|t| t.parse().ok()).collect())
        .unwrap_or_else(|| vec![1, 4, 16]);
    let cores = std::thread::available_parallelism().map_or(1, |n| n.get() as u32);

    let started = Instant::now();
    let tiff = proxy(&raw, cores)?;
    println!(
        "proxy: {raw} → 2048x1365 16-bit TIFF, {} bytes, {:.0} ms",
        tiff.len(),
        started.elapsed().as_secs_f64() * 1e3
    );
    println!(
        "{runs} runs per thread count; wall = the whole convert call, colour = report.color_ms"
    );
    println!("threads | wall min | wall median | colour min | colour median | decode | encode");

    let mut first: Option<Vec<u8>> = None;
    for &threads in &counts {
        // One untimed run to warm the allocator and the page cache.
        preview(&tiff, threads)?;
        let mut wall = Vec::with_capacity(runs);
        let mut colour = Vec::with_capacity(runs);
        let (mut decode, mut encode) = (0u64, 0u64);
        for _ in 0..runs {
            let t = Instant::now();
            let report = preview(&tiff, threads)?;
            wall.push(t.elapsed().as_secs_f64() * 1e3);
            colour.push(report.color_ms);
            decode = report.decode_ms as u64;
            encode = report.encode_ms as u64;
            let out = report.bytes;
            match &first {
                None => first = Some(out),
                Some(f) => assert!(
                    *f == out,
                    "the preview at {threads} threads differs from the first"
                ),
            }
        }
        let (wmin, wmed) = min_median(wall);
        let (cmin, cmed) = min_median(colour);
        println!(
            "{threads:>7} | {wmin:>6.1} ms | {wmed:>9.1} ms | {cmin:>8.0} ms | {cmed:>11.0} ms | {decode:>3} ms | {encode:>3} ms"
        );
    }
    println!("every preview byte-identical across thread counts");
    if let (Some(path), Some(bytes)) = (args.get(4), first) {
        pixl_engine::graph::nodes::pipeline::encode_file::write_encoded_file(path, &bytes)?;
        println!("preview written to {path}");
    }
    Ok(())
}
