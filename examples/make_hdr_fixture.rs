//! Build an HDR test image from an SDR one, so the tone-mapping path can be
//! checked against something whose right answer is known.
//!
//! The SDR pixels are linearised, scaled so that SDR white sits at `white`
//! cd/m² (203 by BT.2408), and encoded with the PQ or HLG transfer into a
//! 16-bit PNG carrying the matching `cICP` chunk. `heif-enc` then wraps that as
//! a 10-bit HEIC with the same nclx signalling:
//!
//! ```sh
//! cargo run --release --example make_hdr_fixture -- tests/images/sfsfs.png /tmp/pq.png pq 1200 203
//! heif-enc -L -p chroma=444 -b 10 --colour_primaries 9 --transfer_characteristic 16 \
//!          --matrix_coefficients 9 /tmp/pq.png -o tests/images/pq_test.heic
//! ```
//!
//! Tone mapping the result back with `Peak::Nits(white)`, the same target peak
//! and `ToneMapOperator::Clip` must reproduce the SDR original: that is the
//! test `tests/conversions.rs` runs.

use pixl_engine::graph::Placement;
use pixl_engine::graph::nodes::pipeline::decode_file::DecodeFile;
use pixl_engine::graph::nodes::pipeline::encode_file::{
    EncodeFile, HdrTransfer, OutputSignal, write_encoded_file,
};
use pixl_engine::graph::nodes::pipeline::resample::Resample;
use pixl_engine::graph::nodes::pipeline::{DecodeScale, FileSource, SourceColour};
use pixl_engine::graph::*;
use pixl_engine::*;
use std::collections::HashMap;

fn main() {
    if let Err(e) = run() {
        eprintln!("error: {e}");
        std::process::exit(1);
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

fn run() -> Result<(), PixlError> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [input, output, transfer, width, white] = args.as_slice() else {
        eprintln!("usage: make_hdr_fixture <in.png> <out.png> <pq|hlg> <width> <white-nits>");
        std::process::exit(2);
    };
    let (transfer, peak) = match transfer.as_str() {
        "pq" => (HdrTransfer::Pq, 10_000.0f32),
        "hlg" => (HdrTransfer::Hlg, 1000.0f32),
        other => {
            return Err(PixlError::invalid_public(
                "transfer",
                format!("{other} is not pq or hlg"),
            ));
        }
    };
    let width: u32 = width
        .parse()
        .map_err(|_| PixlError::invalid_public("width", "must be a pixel count"))?;
    let white: f32 = white
        .parse()
        .map_err(|_| PixlError::invalid_public("white", "must be a luminance in cd/m²"))?;

    let info = probe(Source::Path(input.clone()))?;
    let height = (((info.height as f64) * width as f64 / info.width as f64).round() as u32).max(1);
    let (decode, resample, encode) = (Uid(1), Uid(2), Uid(3));
    let node = |uid, kind, inputs: Vec<(&str, Uid)>| Node {
        uid,
        name: String::new(),
        kind,
        curves: Vec::new(),
        inputs: inputs
            .into_iter()
            .map(|(port, from)| Input {
                port: port.into(),
                from,
            })
            .collect(),
    };
    let graph = Graph {
        nodes: vec![
            node(
                decode,
                NodeKind::DecodeFile(DecodeFile {
                    source: FileSource::Path(input.clone()),
                    input: InputFormat::Png,
                    colour: SourceColour::Stated {
                        space: ColorSpaceRef::Srgb,
                    },
                    gain_map: None,
                    scale: DecodeScale::Full,
                }),
                Vec::new(),
            ),
            node(
                resample,
                NodeKind::Resample(Resample {
                    width,
                    height,
                    resampler: Resampler::Lanczos3,
                }),
                vec![("image", decode)],
            ),
            node(
                encode,
                NodeKind::EncodeFile(EncodeFile {
                    direct: None,
                    encode: Encode::Png {
                        compression: PngCompression::Best,
                        filter: PngFilter::Adaptive,
                    },
                    signal: OutputSignal::Hdr {
                        transfer,
                        peak_nits: peak,
                        limit: HdrLimit::Clip,
                    },
                    depth: Depth::Sixteen,
                    dither: Dither::None,
                    alpha: false,
                    metadata: MetadataPolicy {
                        exif: false,
                        icc: true,
                        xmp: false,
                        iptc: false,
                    },
                    reset_exif_orientation: false,
                }),
                vec![("image", resample)],
            ),
        ],
        outputs: vec![Output {
            name: "file".into(),
            from: encode,
        }],
    };
    let report = render(RenderRequest {
        graph,
        outputs: vec!["file".into()],
        at: Time::ZERO,
        span: RenderSpan::Instant,
        roi: None,
        scale: Rational { num: 1, den: 1 },
        placement: Placement::Cpu,
        threads: pixl_engine::Threads::Scoped(8),
        limits: None,
        cancel: None,
        cache: None,
        resources: empty_resources(),
    })?;
    let bytes = match &report.outputs[0].1 {
        Value::Encoded(b) => b.as_ref().clone(),
        other => {
            return Err(PixlError::invalid_public(
                "out",
                format!("the encoder made {:?}", other.ty()),
            ));
        }
    };
    write_encoded_file(output, &bytes)?;
    println!(
        "{output}: {width}x{height} 16-bit, transfer {transfer:?}, SDR white at {white} cd/m²"
    );
    Ok(())
}
