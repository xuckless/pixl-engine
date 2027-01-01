//! `RawMode::Scene`'s mosaic denoiser (Pass 95b): PMRID on the Bayer planes,
//! by the roster's ref, on the RAW fixtures (`tests/raws/fetch.sh`) and the
//! model (`tests/models/fetch.sh`).

#![cfg(feature = "enhance")]

#[path = "common/onnx.rs"]
mod onnx_model;
#[path = "common/dng.rs"]
mod synthetic;
use onnx_model::onnx_mut;

use pixl_engine::graph::lower::convert::{ConvertGraphReport, Written};
use pixl_engine::graph::*;
use pixl_engine::*;
use serde_json::{Value, json};
use std::path::PathBuf;

#[derive(Debug, Clone, PartialEq)]
enum DVal {
    Word(String),
    Str(String),
    List(Vec<DVal>),
    Struct(String, Vec<(String, DVal)>),
    Call(String, Vec<DVal>),
}

struct DParser<'a> {
    s: &'a [u8],
    i: usize,
}

impl<'a> DParser<'a> {
    fn new(s: &'a str) -> DParser<'a> {
        DParser {
            s: s.as_bytes(),
            i: 0,
        }
    }
    fn skip_ws(&mut self) {
        while self.i < self.s.len() && self.s[self.i].is_ascii_whitespace() {
            self.i += 1;
        }
    }
    fn token(&mut self) -> String {
        self.skip_ws();
        let start = self.i;
        while self.i < self.s.len()
            && !matches!(
                self.s[self.i],
                b' ' | b'\t'
                    | b'\n'
                    | b'\r'
                    | b'{'
                    | b'}'
                    | b'['
                    | b']'
                    | b'('
                    | b')'
                    | b','
                    | b':'
            )
        {
            self.i += 1;
        }
        String::from_utf8_lossy(&self.s[start..self.i]).into_owned()
    }
    fn string(&mut self) -> String {
        self.i += 1;
        let mut out = String::new();
        while self.i < self.s.len() {
            let c = self.s[self.i];
            self.i += 1;
            match c {
                b'"' => break,
                b'\\' => {
                    let e = self.s[self.i];
                    self.i += 1;
                    out.push(match e {
                        b'n' => '\n',
                        b't' => '\t',
                        b'r' => '\r',
                        other => other as char,
                    });
                }
                other => out.push(other as char),
            }
        }
        out
    }
    fn value(&mut self) -> DVal {
        self.skip_ws();
        if self.i >= self.s.len() {
            return DVal::Word(String::new());
        }
        match self.s[self.i] {
            b'"' => DVal::Str(self.string()),
            b'[' => {
                self.i += 1;
                let mut items = Vec::new();
                loop {
                    self.skip_ws();
                    if self.i < self.s.len() && self.s[self.i] == b']' {
                        self.i += 1;
                        break;
                    }
                    items.push(self.value());
                    self.skip_ws();
                    if self.i < self.s.len() && self.s[self.i] == b',' {
                        self.i += 1;
                    }
                }
                DVal::List(items)
            }
            _ => {
                let ident = self.token();
                self.skip_ws();
                if self.i < self.s.len() && self.s[self.i] == b'(' {
                    self.i += 1;
                    let mut args = Vec::new();
                    loop {
                        self.skip_ws();
                        if self.i < self.s.len() && self.s[self.i] == b')' {
                            self.i += 1;
                            break;
                        }
                        args.push(self.value());
                        self.skip_ws();
                        if self.i < self.s.len() && self.s[self.i] == b',' {
                            self.i += 1;
                        }
                    }
                    return DVal::Call(ident, args);
                }
                if self.i < self.s.len() && self.s[self.i] == b'{' {
                    self.i += 1;
                    let mut fields = Vec::new();
                    loop {
                        self.skip_ws();
                        if self.i < self.s.len() && self.s[self.i] == b'}' {
                            self.i += 1;
                            break;
                        }
                        let name = self.token();
                        self.skip_ws();
                        if self.i < self.s.len() && self.s[self.i] == b':' {
                            self.i += 1;
                        }
                        let v = self.value();
                        fields.push((name, v));
                        self.skip_ws();
                        if self.i < self.s.len() && self.s[self.i] == b',' {
                            self.i += 1;
                        }
                    }
                    return DVal::Struct(ident, fields);
                }
                DVal::Word(ident)
            }
        }
    }
}

fn field<'a>(v: &'a DVal, name: &str) -> &'a DVal {
    match v {
        DVal::Struct(_, fs) => fs
            .iter()
            .find(|(k, _)| k == name)
            .map(|(_, v)| v)
            .unwrap_or_else(|| panic!("no field {name} in {v:?}")),
        other => panic!("not a struct for {name}: {other:?}"),
    }
}

fn dstr(v: &DVal) -> &str {
    match v {
        DVal::Str(s) | DVal::Word(s) => s,
        other => panic!("not a string: {other:?}"),
    }
}

fn du64(v: &DVal) -> u64 {
    dstr(v)
        .parse()
        .unwrap_or_else(|_| panic!("not an integer: {v:?}"))
}

fn df32(v: &DVal) -> f32 {
    match dstr(v) {
        "NaN" => f32::NAN,
        "inf" | "infinity" => f32::INFINITY,
        "-inf" | "-infinity" => f32::NEG_INFINITY,
        s => s.parse().unwrap_or_else(|_| panic!("not a float: {v:?}")),
    }
}

fn dbool(v: &DVal) -> bool {
    match dstr(v) {
        "true" => true,
        "false" => false,
        other => panic!("not a bool: {other}"),
    }
}

fn dopt(v: &DVal) -> Option<&DVal> {
    match v {
        DVal::Word(w) if w == "None" => None,
        DVal::Call(name, args) if name == "Some" => Some(&args[0]),
        other => panic!("not an Option: {other:?}"),
    }
}

#[derive(Clone, Debug, PartialEq)]
struct NoiseFit {
    bins: u32,
    tiles: u32,
    r2: f32,
    sigma2_held_at_zero: bool,
    floor_tiles: u32,
}

#[derive(Clone, Debug, PartialEq)]
struct MosaicPlaneNoise {
    plane: String,
    k: f32,
    sigma2: f32,
    fit: Option<NoiseFit>,
}

#[derive(Clone, Debug, PartialEq)]
struct MosaicDenoiseReport {
    model: String,
    provider: String,
    runtime_version: String,
    noise_from: String,
    planes: Vec<MosaicPlaneNoise>,
    tiles: u32,
    input_clipped: u64,
    kept_at_clip: u64,
    model_load_ms: u64,
    session_wait_ms: Option<u64>,
    model_ms: u64,
}

#[derive(Clone, Debug)]
struct RawReport {
    mosaic_denoise: Option<MosaicDenoiseReport>,
}

fn parse_mosaic_report(detail: &str) -> MosaicDenoiseReport {
    let root = DParser::new(detail).value();
    let planes = match field(&root, "planes") {
        DVal::List(items) => items
            .iter()
            .map(|p| MosaicPlaneNoise {
                plane: dstr(field(p, "plane")).to_string(),
                k: df32(field(p, "k")),
                sigma2: df32(field(p, "sigma2")),
                fit: dopt(field(p, "fit")).map(|f| NoiseFit {
                    bins: du64(field(f, "bins")) as u32,
                    tiles: du64(field(f, "tiles")) as u32,
                    r2: df32(field(f, "r2")),
                    sigma2_held_at_zero: dbool(field(f, "sigma2_held_at_zero")),
                    floor_tiles: du64(field(f, "floor_tiles")) as u32,
                }),
            })
            .collect(),
        other => panic!("planes is not a list: {other:?}"),
    };
    let ran = field(&root, "model");
    MosaicDenoiseReport {
        model: dstr(field(ran, "file")).to_string(),
        provider: dstr(field(ran, "provider")).to_string(),
        runtime_version: dstr(field(ran, "runtime_version")).to_string(),
        noise_from: dstr(field(&root, "noise_from")).to_string(),
        planes,
        tiles: du64(field(&root, "tiles")) as u32,
        input_clipped: du64(field(&root, "input_clipped")),
        kept_at_clip: du64(field(&root, "kept_at_clip")),
        model_load_ms: du64(field(&root, "model_load_ms")),
        session_wait_ms: dopt(field(&root, "session_wait_ms")).map(du64),
        model_ms: du64(field(&root, "model_ms")),
    }
}

fn mosaic_report(report: &RenderReport) -> Option<MosaicDenoiseReport> {
    report
        .nodes
        .iter()
        .find(|n| n.kind == "MosaicDenoise")
        .and_then(|n| n.detail.as_deref())
        .map(parse_mosaic_report)
}

fn written_bytes(report: &ConvertGraphReport) -> Vec<u8> {
    match &report.written {
        Written::Bytes(bytes) => bytes.clone(),
        Written::File { path, .. } => std::fs::read(path).unwrap(),
    }
}

fn sink_dims(report: &ConvertGraphReport) -> (usize, usize, usize) {
    let detail = report
        .render
        .nodes
        .iter()
        .find(|n| n.kind == "EncodeFile")
        .and_then(|n| n.detail.as_deref())
        .expect("EncodeFile reports its output");
    let dims = detail.split_whitespace().nth(1).expect("W×H×C");
    let mut it = dims.split('×').map(|s| s.parse::<usize>().unwrap());
    (it.next().unwrap(), it.next().unwrap(), it.next().unwrap())
}

fn repo(path: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(path)
}

fn fixture(name: &str) -> String {
    let path = repo("tests/raws").join(name);
    assert!(
        path.exists(),
        "missing {}: run tests/raws/fetch.sh",
        path.display()
    );
    path.to_string_lossy().into_owned()
}

fn runtime_library() -> String {
    let dir = repo("tests/models/onnxruntime/lib");
    [
        "libonnxruntime.so",
        "libonnxruntime.dylib",
        "onnxruntime.dll",
    ]
    .iter()
    .map(|n| dir.join(n))
    .find(|p| p.exists())
    .unwrap_or_else(|| {
        panic!(
            "no ONNX Runtime under {}: run tests/models/fetch.sh",
            dir.display()
        )
    })
    .to_string_lossy()
    .into_owned()
}

/// `{"$file"}` and `{"$host"}` holes filled.
fn fill(value: &Value, host: &Value) -> Value {
    match value {
        Value::Object(map) if map.len() == 1 && map.contains_key("$file") => {
            let path = repo("tests/models").join(map["$file"].as_str().unwrap());
            assert!(
                path.exists(),
                "missing {}: run tests/models/fetch.sh",
                path.display()
            );
            json!(path.to_string_lossy())
        }
        Value::Object(map) if map.len() == 1 && map.contains_key("$host") => {
            host[map["$host"].as_str().unwrap()].clone()
        }
        Value::Object(map) => Value::Object(
            map.iter()
                .map(|(k, v)| (k.clone(), fill(v, host)))
                .collect(),
        ),
        Value::Array(items) => Value::Array(items.iter().map(|v| fill(v, host)).collect()),
        other => other.clone(),
    }
}

/// PMRID's ref from the roster, on the CPU.
fn pmrid() -> RawDenoiserRef {
    let roster: Value =
        serde_json::from_str(&std::fs::read_to_string(repo("tests/models/roster.json")).unwrap())
            .unwrap();
    let entry = roster["models"]
        .as_array()
        .unwrap()
        .iter()
        .find(|m| m["id"] == "pmrid")
        .expect("pmrid in the roster")
        .clone();
    let host = json!({
        "runtime_library": runtime_library(),
        "provider": "Cpu",
        "session": { "threads": 4, "optimisation": "All", "deterministic": true, "intra_op_spinning": false, "cpu_arena": true, "dimensions": [] },
    });
    serde_json::from_value(fill(&entry["ref"], &host)).unwrap()
}

fn scene(mosaic_denoise: Option<MosaicDenoise>) -> RawMode {
    RawMode::Scene {
        white_balance: RawWhiteBalance::AsShot,
        highlights: Highlights::Clip,
        crop: DngCrop::Best,
        denoise: None,
        resolution: RawResolution::Full,
        colour: CameraColour::Container,
        dng_opcodes: DngOpcodes::APPLY,
        mosaic_denoise,
        demosaic: pixl_engine::SceneDemosaic::Classic,
    }
}

/// The developed frame as a float TIFF's bytes, and the report.
fn develop(path: &str, mode: RawMode, threads: u32) -> Result<(Vec<u8>, RawReport), PixlError> {
    develop_with(path, mode, threads, Vec::new())
}

/// [`develop`], with the caller's model sessions.
fn develop_with(
    path: &str,
    mode: RawMode,
    threads: u32,
    sessions: Vec<std::sync::Arc<ModelSession>>,
) -> Result<(Vec<u8>, RawReport), PixlError> {
    let request = ConvertRequest {
        source: Source::Path(path.to_string()),
        sink: Sink::Bytes,
        input: InputFormat::Raw,
        resize: Resize::None,
        resampler: Resampler::Lanczos3,
        pixel: PixelSpec {
            depth: Some(Depth::F32),
            channels: None,
        },
        encode: Encode::Tiff {
            compression: TiffCompression::None,
        },
        metadata: MetadataPolicy::strip_all(),
        colour: ColourPolicy::Preserve,
        raw: Some(mode),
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
        sessions,
        decode_reduce: None,
    };
    let report = convert(request).map_err(|mut e| {
        if let PixlError::InvalidRequest { field, .. } = &mut e
            && let Some(rest) = field.strip_prefix("nodes[")
            && let Some(end) = rest.find("].")
        {
            let tail = &rest[end + 2..];
            *field = match tail.strip_prefix("mode.") {
                Some(r) => format!("raw.{r}"),
                None => match tail.strip_prefix("denoise.") {
                    Some(r) => format!("raw.mosaic_denoise.{r}"),
                    None if tail == "denoise" => "raw.mosaic_denoise".to_string(),
                    None => tail.to_string(),
                },
            };
        }
        e
    })?;
    let mosaic_denoise = mosaic_report(&report.render);
    Ok((written_bytes(&report), RawReport { mosaic_denoise }))
}

/// A caller's `ModelSession` for the RAW denoiser is one of the request's
/// models: it is accepted, serves the run (nothing loaded, the same bytes),
/// and a session of another model is refused naming the denoiser among the
/// request's models (Pass 95's rest, fixing 95b: `model_uses` had left it
/// out, so the session was refused as matching no model).
#[test]
fn a_session_serves_the_mosaic_denoiser() {
    let cr2 = fixture("canon_350d_portrait.CR2");
    let md = MosaicDenoise {
        model: pmrid(),
        noise: MosaicNoise::Measured,
    };
    let session = ModelSession::load(md.model.model.clone(), None).expect("load PMRID");
    let (without, r0) = develop(&cr2, scene(Some(md.clone())), 4).unwrap();
    let (with, r1) = develop_with(&cr2, scene(Some(md.clone())), 4, vec![session]).unwrap();
    assert!(with == without, "a session never changes a sample");
    let (m0, m1) = (r0.mosaic_denoise.unwrap(), r1.mosaic_denoise.unwrap());
    assert_eq!(m0.session_wait_ms, None);
    assert_eq!(m1.model_load_ms, 0, "the session's model, not a new one");
    assert!(m1.session_wait_ms.is_some());

    let mut other = md.model.model.clone();
    onnx_mut(&mut other).session.threads += 1;
    let stranger = ModelSession::load(other, None).expect("load the other session");
    match develop_with(&cr2, scene(Some(md)), 4, vec![stranger]) {
        Err(PixlError::InvalidRequest { field, detail }) => {
            assert_eq!(field, "sessions[0]");
            assert!(detail.contains("raw.mosaic_denoise.model"), "{detail}");
        }
        other => panic!("a stranger's session: {other:?}"),
    }
}

#[test]
fn pmrid_measures_a_cr2s_noise_denoises_its_mosaic_and_is_the_same_at_any_thread_count() {
    let cr2 = fixture("canon_350d_portrait.CR2");
    let md = MosaicDenoise {
        model: pmrid(),
        noise: MosaicNoise::Measured,
    };
    let (plain, plain_report) = develop(&cr2, scene(None), 8).unwrap();
    assert!(plain_report.mosaic_denoise.is_none());
    let (one, r1) = develop(&cr2, scene(Some(md.clone())), 1).unwrap();
    let (eight, r8) = develop(&cr2, scene(Some(md)), 8).unwrap();
    assert!(one == eight, "the same samples at 1 and 8 threads");
    assert_eq!(
        r1.mosaic_denoise,
        r8.mosaic_denoise.clone().map(|mut r| {
            r.model_load_ms = r1.mosaic_denoise.as_ref().unwrap().model_load_ms;
            r.model_ms = r1.mosaic_denoise.as_ref().unwrap().model_ms;
            r
        })
    );
    let m = r8.mosaic_denoise.unwrap();
    eprintln!("{m:#?}");
    assert_eq!(m.noise_from, "measured");
    assert_eq!(
        m.planes
            .iter()
            .map(|p| p.plane.as_str())
            .collect::<Vec<_>>(),
        ["R", "Gr", "Gb", "B"]
    );
    for p in &m.planes {
        let fit = p.fit.as_ref().expect("a measured plane says how");
        assert!(p.k > 0.0 && p.sigma2 >= 0.0 && fit.bins >= 3, "{p:?}");
    }
    assert!(m.tiles > 1, "a 350D's planes take more than one tile");
    assert_eq!(plain.len(), one.len());
    assert!(plain != one, "the mosaic denoiser changed the frame");

    // `MeasuredFloor` is the same line with σ² also read near black: the
    // same k to the bit, a σ² never under `Measured`'s, and the report
    // says which reading it was.
    let floor = MosaicDenoise {
        model: pmrid(),
        noise: MosaicNoise::MeasuredFloor,
    };
    let (_, rf) = develop(&cr2, scene(Some(floor)), 8).unwrap();
    let f = rf.mosaic_denoise.unwrap();
    assert_eq!(f.noise_from, "measured, with the floor");
    for (line, floor) in m.planes.iter().zip(&f.planes) {
        assert_eq!(line.k.to_bits(), floor.k.to_bits(), "{}", line.plane);
        assert!(floor.sigma2 >= line.sigma2, "{}", line.plane);
        assert_eq!(line.fit.as_ref().map(|f| f.floor_tiles), Some(0));
    }
}

/// Every photosite of a frame at the white level is counted as kept at clip,
/// the odd last row and column (which no model sees) among them.
#[test]
fn every_clipped_photosite_is_counted_as_kept() {
    let file = synthetic::dng(2, &synthetic::RGGB, 1, 65, 65, |_, _| [1.0; 3]);
    let path = std::env::temp_dir().join(format!("pixl-clip-{}.dng", std::process::id()));
    std::fs::write(&path, file).unwrap();
    let md = MosaicDenoise {
        model: pmrid(),
        noise: MosaicNoise::Stated {
            k: 1e-3,
            sigma2: 1e-6,
        },
    };
    let developed = develop(&path.to_string_lossy(), scene(Some(md)), 2);
    std::fs::remove_file(&path).unwrap();
    let report = developed.unwrap().1.mosaic_denoise.unwrap();
    assert_eq!(report.kept_at_clip, 65 * 65);
}

#[test]
fn a_dngs_noise_profile_is_read_and_a_camera_format_has_none() {
    let md = |noise| MosaicDenoise {
        model: pmrid(),
        noise,
    };
    let (_, report) = develop(
        &fixture("google_pixel6pro.dng"),
        scene(Some(md(MosaicNoise::DngNoiseProfile))),
        8,
    )
    .unwrap();
    let m = report.mosaic_denoise.unwrap();
    assert_eq!(m.noise_from, "the DNG's NoiseProfile");
    assert!(
        m.planes.iter().all(|p| p.k > 0.0 && p.fit.is_none()),
        "{m:?}"
    );

    let err = develop(
        &fixture("canon_350d_portrait.CR2"),
        scene(Some(md(MosaicNoise::DngNoiseProfile))),
        8,
    )
    .unwrap_err();
    assert!(
        matches!(err, PixlError::InvalidRequest { ref field, .. } if field == "raw.mosaic_denoise.noise"),
        "{err:?}"
    );
}

#[test]
fn a_mosaic_denoise_is_refused_by_its_field_before_a_byte_is_read() {
    let cases = [
        (
            MosaicNoise::Stated {
                k: 0.0,
                sigma2: 0.0,
            },
            None,
            "raw.mosaic_denoise.noise.k",
        ),
        (
            MosaicNoise::Stated {
                k: 1e-4,
                sigma2: -1.0,
            },
            None,
            "raw.mosaic_denoise.noise.sigma2",
        ),
        (
            MosaicNoise::Measured,
            Some(ModelInput::Dynamic {
                tile: 16,
                overlap: 2,
                multiple: 16,
            }),
            "raw.mosaic_denoise.model.tiling.tile",
        ),
    ];
    for (noise, tiling, field) in cases {
        let mut model = pmrid();
        if let Some(t) = tiling {
            model.tiling = t;
        }
        let err = develop(
            "/nonexistent/photo.CR2",
            scene(Some(MosaicDenoise { model, noise })),
            8,
        )
        .unwrap_err();
        assert!(
            matches!(err, PixlError::InvalidRequest { field: ref f, .. } if f == field),
            "{field}: {err:?}"
        );
    }
}

// ── R1: PMRID against Scene's wavelet denoise on RawNIND's ladders ──────────

/// A request for `path` developed by `mode` into 16-bit samples
/// (`Encode::Pixels`), under `colour`.
fn pixels16(
    path: &str,
    mode: RawMode,
    colour: ColourPolicy,
) -> (Vec<f64>, usize, usize, usize, ConvertGraphReport) {
    let report = convert(ConvertRequest {
        source: Source::Path(path.to_string()),
        sink: Sink::Bytes,
        input: InputFormat::Raw,
        resize: Resize::None,
        resampler: Resampler::Lanczos3,
        pixel: PixelSpec {
            depth: Some(Depth::Sixteen),
            channels: None,
        },
        encode: Encode::Pixels {
            sample: PixelSample::U16,
        },
        metadata: MetadataPolicy::preserve_all(),
        colour,
        raw: Some(mode),
        upscaler: None,
        grade: None,
        dither: Dither::None,
        hdr: None,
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
        sdr: None,
        gain_map: None,
        cancel: None,
        sessions: Vec::new(),
        decode_reduce: None,
    })
    .unwrap_or_else(|e| panic!("{path}: {e}"));
    let bytes = written_bytes(&report);
    let v: Vec<f64> = bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| u16::from_ne_bytes([b[0], b[1]]) as f64 / 65535.0)
        .collect();
    let (w, h, _) = sink_dims(&report);
    let c = v.len() / (w * h);
    (v, w, h, c, report)
}

const SRGB: ColourPolicy = ColourPolicy::ConvertTo {
    to: ColourSpaceRef::Srgb,
    intent: RenderingIntent::RelativeColorimetric,
    black_point_compensation: false,
    gamut: pixl_engine::ConvertGamut::Clip,
};

/// The mosaic as scaled, one sample a photosite, nothing else done.
fn mosaic_mode() -> RawMode {
    RawMode::Develop {
        scaling: true,
        demosaic: false,
        white_balance: false,
        calibrate: false,
        srgb_gamma: false,
        crop: DngCrop::None,
        resolution: RawResolution::Full,
        colour: CameraColour::Container,
        dng_opcodes: DngOpcodes::APPLY,
    }
}

/// `n × n` of a `w`-wide frame of `c` channels at `(x0, y0)`.
fn crop(v: &[f64], w: usize, c: usize, (x0, y0): (usize, usize), n: usize) -> Vec<f64> {
    let mut out = Vec::with_capacity(n * n * c);
    for y in y0..y0 + n {
        out.extend_from_slice(&v[(y * w + x0) * c..(y * w + x0 + n) * c]);
    }
    out
}

/// Per channel, the line `noisy ≈ a·truth + b` on 8 × 8 block means of
/// `n × n` RGB crops (exposure and black differ between the frames).
fn line(noisy: &[f64], truth: &[f64], n: usize) -> [(f64, f64); 3] {
    std::array::from_fn(|ch| {
        let (mut sx, mut sy, mut sxx, mut sxy, mut k) = (0.0, 0.0, 0.0, 0.0, 0.0);
        for by in (0..n).step_by(8) {
            for bx in (0..n).step_by(8) {
                let (mut a, mut b) = (0.0, 0.0);
                for y in by..by + 8 {
                    for x in bx..bx + 8 {
                        a += truth[(y * n + x) * 3 + ch];
                        b += noisy[(y * n + x) * 3 + ch];
                    }
                }
                let (x, y) = (a / 64.0, b / 64.0);
                sx += x;
                sy += y;
                sxx += x * x;
                sxy += x * y;
                k += 1.0;
            }
        }
        let a = (k * sxy - sx * sy) / (k * sxx - sx * sx);
        (a, (sy - a * sx) / k)
    })
}

/// PSNR of `out` taken onto the truth's scale through `fit`, against `truth`.
fn psnr(out: &[f64], truth: &[f64], fit: &[(f64, f64); 3]) -> f64 {
    let mse = out
        .iter()
        .zip(truth)
        .enumerate()
        .map(|(i, (&o, &t))| {
            let (a, b) = fit[i % 3];
            ((o - b) / a - t).powi(2)
        })
        .sum::<f64>()
        / out.len() as f64;
    10.0 * (1.0 / mse).log10()
}

/// The shift (within ±4 px) that best puts `truth` under `noisy`, on luma
/// block means of the central `n × n`.
fn shift(noisy: &[f64], truth: &[f64], w: usize, h: usize, n: usize) -> (isize, isize) {
    let (cx, cy) = ((w - n) / 2, (h - n) / 2);
    let luma = |v: &[f64], x: usize, y: usize| {
        0.2126 * v[(y * w + x) * 3]
            + 0.7152 * v[(y * w + x) * 3 + 1]
            + 0.0722 * v[(y * w + x) * 3 + 2]
    };
    let mut best = (f64::INFINITY, (0, 0));
    for dy in -4isize..=4 {
        for dx in -4isize..=4 {
            let (mut sa, mut sb, mut saa, mut sbb, mut sab, mut k) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
            for y in (cy..cy + n).step_by(2) {
                for x in (cx..cx + n).step_by(2) {
                    let a = luma(noisy, x, y);
                    let b = luma(
                        truth,
                        (x as isize + dx) as usize,
                        (y as isize + dy) as usize,
                    );
                    sa += a;
                    sb += b;
                    saa += a * a;
                    sbb += b * b;
                    sab += a * b;
                    k += 1.0;
                }
            }
            let cov = sab / k - sa / k * sb / k;
            let r = cov / ((saa / k - (sa / k).powi(2)) * (sbb / k - (sb / k).powi(2))).sqrt();
            if -r < best.0 {
                best = (-r, (dx, dy));
            }
        }
    }
    best.1
}

/// The truth's noise fit on the mosaic: per packed plane, `noisy − (a·gt +
/// b)` over the gt's flattest 8 × 8 plane tiles, binned by level, a line
/// `variance = k·x + σ²` through the bins (the ISO 100 frame's own noise
/// left in: it is small beside ISO 1600 and up).
fn gt_fit(
    noisy: &[f64],
    gt: &[f64],
    w: usize,
    h: usize,
    (dx, dy): (isize, isize),
) -> Vec<(f64, f64)> {
    // An even shift keeps the colour filter's phase.
    let (dx, dy) = (dx & !1, dy & !1);
    let at = |v: &[f64], x: isize, y: isize| v[y as usize * w + x as usize];
    let offsets = [(0isize, 0isize), (1, 0), (0, 1), (1, 1)];
    let mut out = Vec::new();
    for (ox, oy) in offsets {
        // (level, residual var, flatness) per tile.
        let mut tiles: Vec<(f64, f64, f64, f64)> = Vec::new();
        let mut y = 16isize;
        while y + 32 < h as isize - 16 {
            let mut x = 16isize;
            while x + 32 < w as isize - 16 {
                let (mut g, mut gg, mut nn, mut gn, mut k) = (0.0, 0.0, 0.0, 0.0, 0.0);
                for j in 0..8 {
                    for i in 0..8 {
                        let (px, py) = (x + 2 * i + ox, y + 2 * j + oy);
                        let t = at(gt, px + dx, py + dy);
                        let s = at(noisy, px, py);
                        g += t;
                        gg += t * t;
                        nn += s;
                        gn += s * s;
                        k += 1.0;
                    }
                }
                let flat = gg / k - (g / k).powi(2);
                tiles.push((g / k, nn / k, gn / k - (nn / k).powi(2), flat));
                x += 16;
            }
            y += 16;
        }
        // The flattest third of the gt's tiles, one gain line through them.
        tiles.sort_by(|a, b| a.3.total_cmp(&b.3));
        tiles.truncate(tiles.len() / 3);
        let k = tiles.len() as f64;
        let (sx, sy) = tiles.iter().fold((0.0, 0.0), |s, t| (s.0 + t.0, s.1 + t.1));
        let sxx = tiles.iter().map(|t| t.0 * t.0).sum::<f64>();
        let sxy = tiles.iter().map(|t| t.0 * t.1).sum::<f64>();
        let a = (k * sxy - sx * sy) / (k * sxx - sx * sx);
        let b = (sy - a * sx) / k;
        // Bins of the noisy frame's level.
        let mut bins = vec![(0.0f64, 0.0f64, 0usize); 32];
        for t in &tiles {
            let level = a * t.0 + b;
            if !(0.02..0.95).contains(&level) {
                continue;
            }
            let i = ((level * 32.0) as usize).min(31);
            bins[i].0 += level;
            bins[i].1 += t.2;
            bins[i].2 += 1;
        }
        let pts: Vec<(f64, f64, f64)> = bins
            .iter()
            .filter(|b| b.2 >= 8)
            .map(|b| (b.0 / b.2 as f64, b.1 / b.2 as f64, b.2 as f64))
            .collect();
        let wsum: f64 = pts.iter().map(|p| p.2).sum();
        let mx = pts.iter().map(|p| p.2 * p.0).sum::<f64>() / wsum;
        let my = pts.iter().map(|p| p.2 * p.1).sum::<f64>() / wsum;
        let sxx: f64 = pts.iter().map(|p| p.2 * (p.0 - mx).powi(2)).sum();
        let sxy: f64 = pts.iter().map(|p| p.2 * (p.0 - mx) * (p.1 - my)).sum();
        let slope = sxy / sxx;
        out.push((slope, my - slope * mx));
    }
    out
}

/// `n × n` RGB crops side by side with a 4 px gap, as an 8-bit PNG.
fn strip(parts: &[Vec<f64>], n: usize) -> Vec<u8> {
    let gap = 4;
    let w = parts.len() * (n + gap) - gap;
    let mut data = vec![255u8; w * n * 3];
    for (k, p) in parts.iter().enumerate() {
        for y in 0..n {
            for x in 0..n {
                for c in 0..3 {
                    data[(y * w + k * (n + gap) + x) * 3 + c] =
                        (p[(y * n + x) * 3 + c].clamp(0.0, 1.0) * 255.0).round() as u8;
                }
            }
        }
    }
    let img = Image {
        width: w as u32,
        height: n as u32,
        channels: 3,
        depth: Depth::Eight,
        data,
        meta: Default::default(),
    };
    let mut info = png::Info::default();
    info.width = w as u32;
    info.height = n as u32;
    info.color_type = png::ColorType::Rgb;
    info.bit_depth = png::BitDepth::Eight;
    let mut out = Vec::new();
    let mut encoder = png::Encoder::with_info(&mut out, info).unwrap();
    encoder.set_compression(png::Compression::Fast);
    encoder.set_filter(png::Filter::NoFilter);
    let mut writer = encoder.write_header().unwrap();
    writer.write_image_data(&img.data).unwrap();
    writer.finish().unwrap();
    out
}

/// R1 (Pass 95b, by hand, heavy): PMRID with its measured noise against no
/// denoise and Scene's wavelet `denoise` (0.6 / 0.5, reach 0.03), on
/// RawNIND's Canon ladders (ISO 1600–12800 against each scene's ISO 100
/// frame). Each frame is developed by Scene into sRGB, 16-bit; four 512²
/// crops (at 30 % and 70 % each way) are compared with the truth after a
/// shift within ±4 px and a per-channel line on block means (exposure and
/// black differ between frames). Beside it, each frame's measured `(k, σ²)`
/// against a fit over the truth pair on the mosaic. `PIXL_RAWNIND` holds
/// `<scene>/*_ISO<n>_*.cr2` and `<scene>/gt/*.cr2` (copied, never mounted);
/// with `PIXL_EYE_REVIEW`, each frame's first crop is written there as a
/// strip: none | wavelet | PMRID | the truth (on the noisy frame's scale).
///
/// ```sh
/// PIXL_RAWNIND=.claude/samples/rawnind cargo test --profile ci --features enhance \
///     --test mosaic_denoise -- --ignored rawnind --nocapture
/// ```
#[test]
#[ignore = "a measurement, by hand: RawNIND is not in the repository"]
fn pmrid_against_the_wavelet_on_rawnind() {
    let dir =
        PathBuf::from(std::env::var("PIXL_RAWNIND").expect("PIXL_RAWNIND: the copied scenes"));
    let review = std::env::var("PIXL_EYE_REVIEW").ok().map(PathBuf::from);
    let wavelet = Denoise {
        luminance: 0.6,
        luminance_detail: 0.5,
        colour: 0.6,
        colour_detail: 0.5,
        reach: 0.03,
    };
    let pmrid = MosaicDenoise {
        model: pmrid(),
        noise: MosaicNoise::Measured,
    };
    let mode = |denoise: Option<Denoise>, md: Option<MosaicDenoise>| RawMode::Scene {
        white_balance: RawWhiteBalance::AsShot,
        highlights: Highlights::Clip,
        crop: DngCrop::Best,
        denoise,
        resolution: RawResolution::Full,
        colour: CameraColour::Container,
        dng_opcodes: DngOpcodes::APPLY,
        mosaic_denoise: md,
        demosaic: pixl_engine::SceneDemosaic::Classic,
    };
    let mut scenes: Vec<PathBuf> = std::fs::read_dir(&dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.is_dir())
        .collect();
    scenes.sort();
    let n = 512;
    let spots = [(0.3, 0.3), (0.7, 0.3), (0.3, 0.7), (0.7, 0.7)];
    // ISO → [(PSNR sum, count); 3] for none, wavelet, PMRID.
    let mut by_iso: std::collections::BTreeMap<u32, [(f64, usize); 3]> = Default::default();
    let mut ms = [0f64; 3];
    eprintln!(
        "| scene | ISO | none dB | wavelet dB | PMRID dB | PMRID ms | measured k / σ² (Gr) | GT fit k / σ² (Gr) |"
    );
    let mut noise_rows = Vec::new();
    for scene in &scenes {
        let name = scene.file_name().unwrap().to_string_lossy().into_owned();
        let gt = std::fs::read_dir(scene.join("gt"))
            .unwrap()
            .map(|e| e.unwrap().path())
            .filter(|p| p.extension().is_some_and(|e| e.eq_ignore_ascii_case("cr2")))
            .min()
            .expect("a ground-truth frame");
        let gt = gt.to_string_lossy().into_owned();
        let (truth, w, h, _, _) = pixels16(&gt, mode(None, None), SRGB);
        let (gt_mosaic, mw, mh, _, _) = pixels16(
            &gt,
            mosaic_mode(),
            ColourPolicy::Assign {
                to: ColourSpaceRef::GenericGray22,
            },
        );
        let mut frames: Vec<(u32, String)> = std::fs::read_dir(scene)
            .unwrap()
            .map(|e| e.unwrap().path())
            .filter(|p| p.is_file())
            .filter_map(|p| {
                let f = p.file_name()?.to_string_lossy().into_owned();
                let iso: u32 = f.split("_ISO").nth(1)?.split('_').next()?.parse().ok()?;
                Some((iso, p.to_string_lossy().into_owned()))
            })
            .collect();
        frames.sort();
        for (iso, path) in frames {
            let mut outs = Vec::new();
            let mut report = None;
            for (k, (d, md)) in [
                (None, None),
                (Some(wavelet), None),
                (None, Some(pmrid.clone())),
            ]
            .into_iter()
            .enumerate()
            {
                let started = std::time::Instant::now();
                let (v, ow, oh, _, r) = pixels16(&path, mode(d, md), SRGB);
                ms[k] += started.elapsed().as_secs_f64() * 1e3;
                assert_eq!((ow, oh), (w, h), "{path}: the truth's size");
                if k == 2 {
                    report = mosaic_report(&r.render);
                }
                outs.push(v);
            }
            let (dx, dy) = shift(&outs[0], &truth, w, h, 1024.min(w.min(h) - 16));
            let row = by_iso.entry(iso).or_default();
            let mut line_sums = [0f64; 3];
            for (s, (fx, fy)) in spots.into_iter().enumerate() {
                let x0 = ((w as f64 * fx) as usize)
                    .saturating_sub(n / 2)
                    .clamp(8, w - n - 8);
                let y0 = ((h as f64 * fy) as usize)
                    .saturating_sub(n / 2)
                    .clamp(8, h - n - 8);
                let t = crop(
                    &truth,
                    w,
                    3,
                    ((x0 as isize + dx) as usize, (y0 as isize + dy) as usize),
                    n,
                );
                let noisy = crop(&outs[0], w, 3, (x0, y0), n);
                let fit = line(&noisy, &t, n);
                for (k, o) in outs.iter().enumerate() {
                    let p = psnr(&crop(o, w, 3, (x0, y0), n), &t, &fit);
                    row[k].0 += p;
                    row[k].1 += 1;
                    line_sums[k] += p / 4.0;
                }
                if let (Some(r), 0) = (&review, s) {
                    // The truth taken onto the noisy frame's scale.
                    let truth_seen: Vec<f64> = t
                        .iter()
                        .enumerate()
                        .map(|(i, &v)| fit[i % 3].0 * v + fit[i % 3].1)
                        .collect();
                    let parts: Vec<Vec<f64>> = outs
                        .iter()
                        .map(|o| crop(o, w, 3, (x0, y0), n))
                        .chain([truth_seen])
                        .collect();
                    std::fs::create_dir_all(r).unwrap();
                    std::fs::write(r.join(format!("{name}_ISO{iso}.png")), strip(&parts, n))
                        .unwrap();
                }
            }
            let (noisy_mosaic, nw, nh, _, _) = pixels16(
                &path,
                mosaic_mode(),
                ColourPolicy::Assign {
                    to: ColourSpaceRef::GenericGray22,
                },
            );
            assert_eq!((nw, nh), (mw, mh));
            let fits = gt_fit(&noisy_mosaic, &gt_mosaic, mw, mh, (dx, dy));
            let m = report.expect("PMRID's report");
            let gr = &m.planes[1];
            eprintln!(
                "| {name} | {iso} | {:.2} | {:.2} | {:.2} | {} | {:.3e} / {:.3e} | {:.3e} / {:.3e} |",
                line_sums[0],
                line_sums[1],
                line_sums[2],
                m.model_ms,
                gr.k,
                gr.sigma2,
                fits[1].0,
                fits[1].1
            );
            noise_rows.push((name.clone(), iso, m.planes.clone(), fits));
        }
    }
    eprintln!("\nRawNIND Canon, the mean over scenes and crops (PSNR dB):");
    eprintln!("| ISO | crops | none | wavelet (0.6/0.5, reach 0.03) | PMRID (measured) |");
    for (iso, row) in &by_iso {
        let c = row[0].1 as f64;
        eprintln!(
            "| {iso} | {} | {:.2} | {:.2} | {:.2} |",
            row[0].1,
            row[0].0 / c,
            row[1].0 / c,
            row[2].0 / c
        );
    }
    eprintln!("\nThe noise per plane, measured against the GT pair's fit (k / σ²):");
    for (scene, iso, planes, fits) in &noise_rows {
        let cells: Vec<String> = planes
            .iter()
            .zip(fits)
            .map(|(p, f)| {
                format!(
                    "{} {:.3e}/{:.3e} vs {:.3e}/{:.3e}",
                    p.plane, p.k, p.sigma2, f.0, f.1
                )
            })
            .collect();
        eprintln!("| {scene} | {iso} | {} |", cells.join(" | "));
    }
    eprintln!(
        "\nmean develop ms per frame: none {:.0}, wavelet {:.0}, PMRID {:.0}",
        ms[0] / noise_rows.len() as f64,
        ms[1] / noise_rows.len() as f64,
        ms[2] / noise_rows.len() as f64
    );
}

/// R2's RawNIND crops (Pass 95b, by hand): for the research script
/// `demosaic_r2.py`, each frame's sensor read by LibRaw (`raw::cross_check`),
/// four crops of 528² (R1's spots on the active area, even so each keeps the
/// file's CFA phase) scaled `(v − black)/(white − black)` and white-balanced
/// by the as-shot neutral (green 1), as little-endian f32 in `PIXL_R2`
/// (`<name>.linear.f32`), listed in `rawnind.json` with their ISO and the
/// ISO 100 crop each noisy one is scored against.
#[test]
#[ignore = "R2, by hand: RawNIND is not in the repository"]
fn r2_rawnind_mosaics() {
    panic!(
        "raw::cross_check is not part of the graph-era public API; export the sensor through the graph instead"
    );
}
