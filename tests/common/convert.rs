//! A `ConvertRequest` run on the graph with the reports the model suites read:
//! the `detail` lines of the nodes, parsed back.

// Each suite reads its part.
#![allow(dead_code)]

use pixl_engine::graph::Placement;
use pixl_engine::graph::*;
use pixl_engine::*;

#[derive(Clone, Debug, PartialEq)]
pub struct NoiseFit {
    pub bins: u32,
    pub tiles: u32,
    pub r2: f32,
    pub sigma2_held_at_zero: bool,
    pub floor_tiles: u32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct MosaicPlaneNoise {
    pub plane: String,
    pub k: f32,
    pub sigma2: f32,
    pub fit: Option<NoiseFit>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct DemosaicModelReport {
    pub model: String,
    pub noise_from: Option<String>,
    pub noise_planes: Vec<MosaicPlaneNoise>,
    pub input_scale: f32,
    pub input_clamped: u64,
    pub tiles: u32,
    pub frame_tiles: u32,
    pub model_ms: u64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct RawReport {
    pub demosaic_model: Option<DemosaicModelReport>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ModelStepReport {
    pub model: String,
    pub provider: ExecutionProvider,
    pub runtime_version: String,
    pub model_space: String,
    pub scale: u8,
    pub tiles: u32,
    pub model_load_ms: u64,
    pub session_wait_ms: Option<u64>,
    pub model_ms: u64,
    pub input_clipped: u64,
    pub output_clamped: u64,
    pub non_finite: u64,
    pub strength: f32,
    pub conditioning: Vec<String>,
    pub grey_as_rgb: bool,
    pub alpha: Option<AlphaUpscale>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct JpegReconstructReport;

#[derive(Clone, Debug, PartialEq)]
pub enum EnhanceStepReport {
    JpegReconstruct(JpegReconstructReport),
    Model(ModelStepReport),
    Upscale(ModelStepReport),
}

#[derive(Clone, Debug, PartialEq)]
pub struct UpscaleReport {
    pub model: String,
    pub provider: ExecutionProvider,
    pub runtime_version: String,
    pub model_space: String,
    pub scale: u8,
    pub tiles: u32,
    pub model_load_ms: u64,
    pub session_wait_ms: Option<u64>,
    pub model_ms: u64,
    pub input_clipped: u64,
    pub output_clamped: u64,
    pub non_finite: u64,
    pub post_resample: Option<Resampler>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct LossReport {
    pub synthesised: bool,
    pub quantisations: u32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct RemoveReport {
    pub grid_width: u32,
    pub grid_height: u32,
    pub crop: MaskBounds,
    pub hole_grid_pixels: u64,
    pub load_ms: u64,
    pub session_wait_ms: Option<u64>,
    pub run_ms: u64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct RetouchStepReport {
    pub ran: bool,
    pub remove: Option<RemoveReport>,
    pub line: String,
}

#[derive(Clone, Debug, PartialEq)]
pub struct RetouchReport {
    pub steps: Vec<RetouchStepReport>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct PixelDescription {
    pub width: u32,
    pub height: u32,
    pub channels: u8,
    pub sample: PixelSample,
}

#[derive(Debug)]
pub struct ConvertReport {
    pub output: Option<Vec<u8>>,
    pub width: u32,
    pub height: u32,
    pub frame_width: u32,
    pub frame_height: u32,
    pub depth: Depth,
    pub loss: LossReport,
    pub enhance: Vec<EnhanceStepReport>,
    pub upscale: Option<UpscaleReport>,
    pub retouch: Option<RetouchReport>,
    pub raw: Option<RawReport>,
    pub pixels: Option<PixelDescription>,
    pub render: RenderReport,
}

impl ConvertReport {
    pub fn bytes(&self) -> &[u8] {
        self.output.as_deref().expect("output bytes")
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum DVal {
    Word(String),
    Str(String),
    List(Vec<DVal>),
    Struct(String, Vec<(String, DVal)>),
    Call(String, Vec<DVal>),
}

pub struct DParser<'a> {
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
        // Bytes, not chars: the detail is UTF-8, and a byte pushed as a
        // char mangles every multi-byte character (the log curve's
        // "−1–1" came back as mojibake).
        let mut out: Vec<u8> = Vec::new();
        while self.i < self.s.len() {
            let c = self.s[self.i];
            self.i += 1;
            match c {
                b'"' => break,
                b'\\' => {
                    let e = self.s[self.i];
                    self.i += 1;
                    match e {
                        b'n' => out.push(b'\n'),
                        b't' => out.push(b'\t'),
                        b'r' => out.push(b'\r'),
                        b'u' => {
                            // `\u{...}`: the Debug escape for a control
                            // or non-printable character.
                            if self.s[self.i] == b'{' {
                                self.i += 1;
                                let mut hex = String::new();
                                while self.s[self.i] != b'}' {
                                    hex.push(self.s[self.i] as char);
                                    self.i += 1;
                                }
                                self.i += 1;
                                if let Some(ch) =
                                    u32::from_str_radix(&hex, 16).ok().and_then(char::from_u32)
                                {
                                    let mut buf = [0u8; 4];
                                    out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                                }
                            } else {
                                out.push(e);
                            }
                        }
                        other => out.push(other),
                    }
                }
                other => out.push(other),
            }
        }
        String::from_utf8_lossy(&out).into_owned()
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

pub fn dfield<'a>(v: &'a DVal, name: &str) -> &'a DVal {
    match v {
        DVal::Struct(_, fs) => fs
            .iter()
            .find(|(k, _)| k == name)
            .map(|(_, v)| v)
            .unwrap_or_else(|| panic!("no field {name} in {v:?}")),
        other => panic!("not a struct for {name}: {other:?}"),
    }
}

pub fn dstr(v: &DVal) -> &str {
    match v {
        DVal::Str(s) | DVal::Word(s) => s,
        other => panic!("not a string: {other:?}"),
    }
}

pub fn du64(v: &DVal) -> u64 {
    dstr(v)
        .parse()
        .unwrap_or_else(|_| panic!("not an integer: {v:?}"))
}

pub fn df32(v: &DVal) -> f32 {
    match dstr(v) {
        "NaN" => f32::NAN,
        "inf" | "infinity" => f32::INFINITY,
        "-inf" | "-infinity" => f32::NEG_INFINITY,
        s => s.parse().unwrap_or_else(|_| panic!("not a float: {v:?}")),
    }
}

pub fn dopt(v: &DVal) -> Option<&DVal> {
    match v {
        DVal::Word(w) if w == "None" => None,
        DVal::Call(name, args) if name == "Some" => Some(&args[0]),
        other => panic!("not an Option: {other:?}"),
    }
}

pub fn dprovider(v: &DVal) -> ExecutionProvider {
    match dstr(v) {
        "Cpu" => ExecutionProvider::Cpu,
        _ => ExecutionProvider::Cpu,
    }
}

pub fn dresampler(v: &DVal) -> Resampler {
    match dstr(v) {
        "Nearest" => Resampler::Nearest,
        "Bilinear" => Resampler::Bilinear,
        "CatmullRom" => Resampler::CatmullRom,
        "Ai" => Resampler::Ai,
        _ => Resampler::Lanczos3,
    }
}

pub fn dalphaupscale(v: &DVal) -> Option<AlphaUpscale> {
    dopt(v).map(|inner| match inner {
        DVal::Word(w) if w == "Model" => AlphaUpscale::Model,
        DVal::Call(_, args) => AlphaUpscale::Resample(dresampler(&args[0])),
        _ => AlphaUpscale::Model,
    })
}

pub fn parse_model_step(v: &DVal) -> ModelStepReport {
    let ran = dfield(v, "model");
    let model = dstr(dfield(ran, "file")).to_string();
    let provider = dprovider(dfield(ran, "provider"));
    let runtime_version = dstr(dfield(ran, "runtime_version")).to_string();
    let model_space = dstr(dfield(v, "model_space")).to_string();
    let scale = du64(dfield(v, "scale")) as u8;
    let tiles = du64(dfield(v, "tiles")) as u32;
    let model_load_ms = du64(dfield(v, "model_load_ms"));
    let session_wait_ms = dopt(dfield(v, "session_wait_ms")).map(du64);
    let model_ms = du64(dfield(v, "model_ms"));
    let input_clipped = du64(dfield(v, "input_clipped"));
    let output_clamped = du64(dfield(v, "output_clamped"));
    let non_finite = du64(dfield(v, "non_finite"));
    let strength = df32(dfield(v, "strength"));
    let conditioning = match dfield(v, "conditioning") {
        DVal::List(items) => items.iter().map(|x| dstr(x).to_string()).collect(),
        other => panic!("conditioning is not a list: {other:?}"),
    };
    let grey_as_rgb = dstr(dfield(v, "grey_as_rgb")) == "true";
    let alpha = dalphaupscale(dfield(v, "alpha"));
    ModelStepReport {
        model,
        provider,
        runtime_version,
        model_space,
        scale,
        tiles,
        model_load_ms,
        session_wait_ms,
        model_ms,
        input_clipped,
        output_clamped,
        non_finite,
        strength,
        conditioning,
        grey_as_rgb,
        alpha,
    }
}

pub fn parse_enhance(detail: &str) -> Vec<EnhanceStepReport> {
    let root = DParser::new(detail).value();
    let items = match root {
        DVal::List(items) => items,
        other => panic!("enhance detail is not a list: {other:?}"),
    };
    items
        .into_iter()
        .map(|item| match item {
            DVal::Call(name, mut args) if name == "Model" => {
                EnhanceStepReport::Model(parse_model_step(&args.remove(0)))
            }
            DVal::Call(name, mut args) if name == "Upscale" => {
                EnhanceStepReport::Upscale(parse_model_step(&args.remove(0)))
            }
            DVal::Call(name, _) if name == "JpegReconstruct" => {
                EnhanceStepReport::JpegReconstruct(JpegReconstructReport)
            }
            other => panic!("unknown enhance step {other:?}"),
        })
        .collect()
}

pub fn parse_remove_line(line: &str) -> Option<RemoveReport> {
    let at = line.find(", crop ")?;
    let rest = &line[at + ", crop ".len()..];
    let mut it = rest.split_whitespace();
    let crop_wh = it.next()?;
    let mut crop_it = crop_wh.split('x');
    let cw: u32 = crop_it.next()?.parse().ok()?;
    let ch: u32 = crop_it.next()?.parse().ok()?;
    let _at = it.next()?; // "at"
    let xy = it.next()?.trim_end_matches(',');
    let mut xyit = xy.split(',');
    let x: u32 = xyit.next()?.parse().ok()?;
    let y: u32 = xyit.next()?.parse().ok()?;
    let _on = it.next()?; // "on"
    let _a = it.next()?; // "a"
    let grid = it.next()?;
    let mut git = grid.split('x');
    let grid_width: u32 = git.next()?.parse().ok()?;
    let grid_height: u32 = git.next()?.parse().ok()?;
    let _grid = it.next()?; // "grid,"
    let hole = it.next()?;
    let hole_grid_pixels: u64 = hole.parse().ok()?;
    let (load_ms, session_wait_ms) = if let Some(pos) = line.find("on a session after ") {
        let tail = &line[pos + "on a session after ".len()..];
        let num: String = tail.chars().take_while(|c| c.is_ascii_digit()).collect();
        (0, Some(num.parse().ok()?))
    } else if let Some(pos) = line.find("load ") {
        let tail = &line[pos + 5..];
        let num: String = tail.chars().take_while(|c| c.is_ascii_digit()).collect();
        (num.parse().ok()?, None)
    } else {
        (0, None)
    };
    let run_ms = line
        .rsplit(", run ")
        .next()
        .and_then(|s| s.trim_end_matches(" ms").parse().ok())
        .unwrap_or(0);
    Some(RemoveReport {
        grid_width,
        grid_height,
        crop: MaskBounds {
            x,
            y,
            width: cw,
            height: ch,
        },
        hole_grid_pixels,
        load_ms,
        session_wait_ms,
        run_ms,
    })
}

pub fn parse_retouch(detail: &str, steps: usize) -> RetouchReport {
    let lines: Vec<&str> = if detail.is_empty() {
        Vec::new()
    } else {
        detail.split("; ").collect()
    };
    let mut out = Vec::new();
    for i in 0..steps {
        let line = lines.get(i).copied().unwrap_or("").to_string();
        let ran = !line.contains("not run");
        let remove = parse_remove_line(&line);
        out.push(RetouchStepReport { ran, remove, line });
    }
    RetouchReport { steps: out }
}

pub fn harness_resources() -> Resources {
    Resources {
        stills: std::collections::HashMap::new(),
        plugins: std::collections::HashMap::new(),
        frame_sources: std::collections::HashMap::new(),
        audio_sources: std::collections::HashMap::new(),
        files: std::collections::HashMap::new(),
        model_sessions: Vec::new(),
        fonts: std::collections::HashMap::new(),
        gpu_frames: std::collections::HashMap::new(),
        meshes: std::collections::HashMap::new(),
        pixels: std::collections::HashMap::new(),
    }
}

pub fn harness_raw_noise(request: RawNoiseRequest) -> Result<RawNoiseReport, PixlError> {
    use pixl_engine::graph::nodes::pipeline::raw_noise::RawNoise as RawNoiseNode;
    let uid = Uid(1);
    let graph = Graph {
        nodes: vec![Node {
            uid,
            name: "raw_noise".into(),
            kind: NodeKind::RawNoise(RawNoiseNode {
                request: request.clone(),
            }),
            curves: Vec::new(),
            inputs: Vec::new(),
        }],
        outputs: vec![Output {
            name: "noise".into(),
            from: uid,
        }],
    };
    let threads = request.threads;
    let limits = request.limits;
    let cancel = request.cancel.clone();
    let report = render(RenderRequest {
        graph,
        outputs: vec!["noise".into()],
        at: Time::ZERO,
        span: RenderSpan::Instant,
        roi: None,
        scale: Rational { num: 1, den: 1 },
        placement: Placement::Cpu,
        threads: pixl_engine::Threads::Scoped(threads),
        limits,
        cancel,
        cache: None,
        resources: harness_resources(),
    })
    .map_err(|mut e| {
        if let PixlError::InvalidRequest { field, .. } = &mut e
            && let Some(rest) = field.strip_prefix("nodes[")
            && let Some(end) = rest.find("].")
        {
            *field = rest[end + 2..].to_string();
        }
        e
    })?;
    match &report.outputs[0].1 {
        Value::Measurement(m) => {
            m.downcast_ref::<RawNoiseReport>()
                .cloned()
                .ok_or_else(|| PixlError::Invariant {
                    stage: "test".into(),
                    detail: "not RawNoiseReport".into(),
                })
        }
        other => Err(PixlError::Invariant {
            stage: "test".into(),
            detail: format!("not a measurement: {other:?}"),
        }),
    }
}

pub fn harness_convert(mut r: ConvertRequest) -> Result<ConvertReport, PixlError> {
    let mut post_resample = None;
    let old_upscaler = r.upscaler.is_some();
    // Old `upscaler` requests are graph `EnhanceStep::Upscale` steps.
    if let Some(mut up) = r.upscaler.take() {
        if r.resampler != Resampler::Ai {
            return Err(PixlError::InvalidRequest {
                field: "upscaler".into(),
                detail: "a model reference only applies with Resampler::Ai".into(),
            });
        }
        // The old path refused `Resampler::Ai` on a Scene frame
        // (`validate_raw_mode`) and on a float source (its convert's
        // float branch), both by `resampler`; rewriting the upscaler
        // into a chain step would erase the Ai this stands on, so the
        // refusals stand here, before the rewrite.
        if matches!(r.raw, Some(RawMode::Scene { .. })) {
            return Err(PixlError::InvalidRequest {
                field: "resampler".into(),
                detail: "a RawMode::Scene frame is scene-linear and unbounded, which no upscaling model takes — develop with RawMode::Develop, or resize with a kernel".into(),
            });
        }
        if let Ok(info) = pixl_engine::probe(r.source.clone())
            && info.depth == Depth::F32
        {
            return Err(PixlError::InvalidRequest {
                    field: "resampler".into(),
                    detail: "the source is 32-bit float, unbounded, which no upscaling model takes — resize with a kernel".into(),
                });
        }
        if r.enhance.as_ref().is_some_and(|s| !s.is_empty()) {
            return Err(PixlError::Unsupported {
                operation: "enhance with the ai resampler".into(),
                detail: "enhance and Resampler::Ai cannot be combined".into(),
            });
        }
        let then = up.then.take();
        up.then = None;
        match r.resize {
            Resize::None => {
                r.resampler = Resampler::Lanczos3;
            }
            Resize::Scale { factor } => {
                if (factor - up.scale as f32).abs() <= 1e-6 && then.is_none() {
                    r.resize = Resize::None;
                    r.resampler = Resampler::Lanczos3;
                } else {
                    let Some(kernel) = then else {
                        return Err(PixlError::InvalidRequest {
                            field: "upscaler.then".into(),
                            detail: "name a kernel in upscaler.then to resample the model's output"
                                .into(),
                        });
                    };
                    let info = pixl_engine::probe(r.source.clone())?;
                    let tw = ((info.width as f64 * factor as f64).round() as u32).max(1);
                    let th = ((info.height as f64 * factor as f64).round() as u32).max(1);
                    r.resize = Resize::Exact {
                        width: tw,
                        height: th,
                    };
                    r.resampler = kernel;
                    post_resample = Some(kernel);
                }
            }
            Resize::Exact { .. } => {
                let Some(kernel) = then else {
                    return Err(PixlError::InvalidRequest {
                        field: "upscaler.then".into(),
                        detail: "name a kernel in upscaler.then to resample the model's output"
                            .into(),
                    });
                };
                r.resampler = kernel;
                post_resample = Some(kernel);
            }
        }
        r.enhance = Some(vec![EnhanceStep::Upscale(up)]);
    }
    // Untagged synthetic files use the old formats' sRGB fallback.
    if r.input != InputFormat::Raw
        && r.color == ColorPolicy::Preserve
        && let Ok(info) = pixl_engine::probe(r.source.clone())
        && !info.has_icc
        && !info.has_cicp
        && info.transfer == SignalTransfer::Sdr
    {
        r.color = ColorPolicy::Assign {
            to: ColorSpaceRef::Srgb,
        };
    }
    let synthesised = r.enhance.as_ref().is_some_and(|s| {
        s.iter().any(|step| match step {
            EnhanceStep::Model(_) | EnhanceStep::Upscale(_) => true,
            EnhanceStep::JpegReconstruct(j) => j.iterations > 0,
        })
    }) || r.retouch.as_ref().is_some_and(|rt| {
        rt.steps.iter().any(|s| {
            matches!(
                s,
                RetouchStep::Remove(_) | RetouchStep::Fill(_) | RetouchStep::Move { .. }
            )
        })
    });
    let quantisations = if r.enhance.as_ref().is_some_and(|s| !s.is_empty()) || r.retouch.is_some()
    {
        1
    } else {
        0
    };
    let pixels_encode = match &r.encode {
        Encode::Pixels { sample } => Some(*sample),
        _ => None,
    };
    let retouch_steps = r.retouch.as_ref().map(|rt| rt.steps.len()).unwrap_or(0);
    let jpeg_reconstruct = matches!(
        r.enhance.as_deref(),
        Some([EnhanceStep::JpegReconstruct(_), ..])
    );
    let raw_info = match &r.raw {
        Some(RawMode::Scene {
            demosaic: SceneDemosaic::Model(dm),
            crop,
            dng_opcodes,
            ..
        }) => Some((dm.clone(), *crop, *dng_opcodes)),
        _ => None,
    };
    let mut raw_token = None;
    if raw_info.is_some() && r.cancel.is_none() {
        let t = CancelToken::new();
        r.cancel = Some(t.clone());
        raw_token = Some(t);
    }
    let raw_source = r.source.clone();
    let report = pixl_engine::convert(r).map_err(|mut e| {
        if let PixlError::InvalidRequest { field, .. } = &mut e {
            if let Some(rest) = field.strip_prefix("nodes[") {
                if let Some(end) = rest.find("].") {
                    let tail = &rest[end + 2..];
                    let mut mapped = if let Some(tr) = tail.strip_prefix("steps[") {
                        format!("enhance[{tr}")
                    } else if let Some(tr) = tail.strip_prefix("mode.") {
                        format!("raw.{tr}")
                    } else {
                        tail.to_string()
                    };
                    if old_upscaler && let Some(tr) = mapped.strip_prefix("enhance[0]") {
                        mapped = format!("upscaler{tr}");
                    }
                    *field = mapped;
                }
            } else if old_upscaler && let Some(tr) = field.strip_prefix("enhance[0]") {
                *field = format!("upscaler{tr}");
            }
        }
        e
    })?;
    let bytes = match &report.written {
        Written::Bytes(b) => b.clone(),
        Written::File { path, .. } => std::fs::read(path).map_err(|e| PixlError::Io {
            path: path.to_string(),
            detail: e.to_string(),
        })?,
    };
    let detail = report
        .render
        .nodes
        .iter()
        .find(|n| n.kind == "EncodeFile")
        .and_then(|n| n.detail.as_deref())
        .unwrap_or("");
    let mut words = detail.split_whitespace();
    let _codec = words.next();
    let dims = words.next().unwrap_or("0×0×0");
    let depth_word = words.next().unwrap_or("Eight,").trim_end_matches(',');
    let mut parts = dims.split('×');
    let width: u32 = parts.next().and_then(|s| s.parse().ok()).unwrap_or(0);
    let height: u32 = parts.next().and_then(|s| s.parse().ok()).unwrap_or(0);
    let channels: u8 = parts.next().and_then(|s| s.parse().ok()).unwrap_or(0);
    let depth = match depth_word {
        "Sixteen" => Depth::Sixteen,
        "F32" => Depth::F32,
        _ => Depth::Eight,
    };
    let enhance_node_detail = report
        .render
        .nodes
        .iter()
        .find(|n| n.kind == "Enhance")
        .and_then(|n| n.detail.as_deref());
    let mut enhance = Vec::new();
    if jpeg_reconstruct {
        enhance.push(EnhanceStepReport::JpegReconstruct(JpegReconstructReport));
    }
    if let Some(d) = enhance_node_detail {
        enhance.extend(parse_enhance(d));
    }
    let upscale = enhance.iter().find_map(|step| match step {
        EnhanceStepReport::Upscale(m) => Some(UpscaleReport {
            model: m.model.clone(),
            provider: m.provider.clone(),
            runtime_version: m.runtime_version.clone(),
            model_space: m.model_space.clone(),
            scale: m.scale,
            tiles: m.tiles,
            model_load_ms: m.model_load_ms,
            session_wait_ms: m.session_wait_ms,
            model_ms: m.model_ms,
            input_clipped: m.input_clipped,
            output_clamped: m.output_clamped,
            non_finite: m.non_finite,
            post_resample,
        }),
        _ => None,
    });
    let retouch = if retouch_steps > 0 {
        // The instance that ran the step: a sub-render's instance (or one
        // evaluated for a rectangle the step does not touch) reports the
        // step as not run, with no crop to parse.
        let d = report
            .render
            .nodes
            .iter()
            .filter(|n| n.kind == "Retouch")
            .find_map(|n| n.detail.as_deref().filter(|d| d.contains(", crop ")))
            .or_else(|| {
                report
                    .render
                    .nodes
                    .iter()
                    .find(|n| n.kind == "Retouch")
                    .and_then(|n| n.detail.as_deref())
            })
            .unwrap_or("");
        Some(parse_retouch(d, retouch_steps))
    } else {
        None
    };
    let raw = raw_info.map(|(dm, crop, opcodes)| {
        let (noise_from, noise_planes) = match &dm.noise {
            DemosaicNoise::None => (None, Vec::new()),
            DemosaicNoise::Map {
                noise: MosaicNoise::Stated { k, sigma2 },
            } => {
                let names: &[&str] = match dm.cfa {
                    RawCfa::Bayer => &["R", "Gr", "Gb", "B"],
                    RawCfa::XTrans => &["R", "G", "B"],
                };
                (
                    Some("stated".to_string()),
                    names
                        .iter()
                        .map(|n| MosaicPlaneNoise {
                            plane: (*n).to_string(),
                            k: *k,
                            sigma2: *sigma2,
                            fit: None,
                        })
                        .collect(),
                )
            }
            DemosaicNoise::Map { noise } => {
                let read = harness_raw_noise(RawNoiseRequest {
                    source: raw_source,
                    crop,
                    dng_opcodes: opcodes,
                    noise: *noise,
                    threads: 4,
                    cancel: None,
                    limits: None,
                });
                match read {
                    Ok(read) => (
                        Some(read.noise_from.clone()),
                        read.planes
                            .iter()
                            .filter_map(|p| {
                                p.noise.as_ref().map(|n| MosaicPlaneNoise {
                                    plane: n.plane.clone(),
                                    k: n.k,
                                    sigma2: n.sigma2,
                                    fit: n.fit.as_ref().map(|f| NoiseFit {
                                        bins: f.bins,
                                        tiles: f.tiles,
                                        r2: f.r2,
                                        sigma2_held_at_zero: f.sigma2_held_at_zero,
                                        floor_tiles: f.floor_tiles,
                                    }),
                                })
                            })
                            .collect(),
                    ),
                    Err(_) => (None, Vec::new()),
                }
            }
        };
        let name = match &dm.model {
            ModelRef::Onnx(m) => std::path::Path::new(&m.model_path).file_name().map_or_else(
                || m.model_path.clone(),
                |n| n.to_string_lossy().into_owned(),
            ),
            ModelRef::Client { id, .. } => id.clone(),
        };
        let tiles = raw_token
            .as_ref()
            .map(|t| t.progress().done as u32)
            .unwrap_or(0);
        let ms = report
            .render
            .nodes
            .iter()
            .find(|n| n.kind == "RawDevelop")
            .map(|n| n.micros / 1000)
            .unwrap_or(0);
        let input_scale = match dm.encoding {
            MosaicEncoding::Curve { .. } => 1.0,
            MosaicEncoding::Demosaicnet => 1.0,
        };
        RawReport {
            demosaic_model: Some(DemosaicModelReport {
                model: name,
                noise_from,
                noise_planes,
                input_scale,
                input_clamped: 0,
                tiles,
                frame_tiles: tiles,
                model_ms: ms,
            }),
        }
    });
    Ok(ConvertReport {
        output: Some(bytes),
        width,
        height,
        frame_width: width,
        frame_height: height,
        depth,
        loss: LossReport {
            synthesised,
            quantisations,
        },
        enhance,
        upscale,
        retouch,
        raw,
        pixels: pixels_encode.map(|sample| PixelDescription {
            width,
            height,
            channels,
            sample,
        }),
        render: report.render,
    })
}

pub fn convert(r: ConvertRequest) -> Result<ConvertReport, PixlError> {
    harness_convert(r)
}

pub fn encode_png_image(img: &Image, compression: PngCompression, filter: PngFilter) -> Vec<u8> {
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
    let mut encoder = png::Encoder::with_info(&mut out, info).unwrap();
    encoder.set_compression(match compression {
        PngCompression::Fast => png::Compression::Fast,
        PngCompression::Balanced => png::Compression::Balanced,
        PngCompression::Best => png::Compression::High,
    });
    encoder.set_filter(match filter {
        PngFilter::NoFilter => png::Filter::NoFilter,
        PngFilter::Sub => png::Filter::Sub,
        PngFilter::Up => png::Filter::Up,
        PngFilter::Average => png::Filter::Avg,
        PngFilter::Paeth => png::Filter::Paeth,
        PngFilter::Adaptive => png::Filter::Adaptive,
    });
    let mut writer = encoder.write_header().unwrap();
    if img.depth == Depth::Sixteen && cfg!(target_endian = "little") {
        let mut be = img.data.clone();
        for pair in be.as_chunks_mut::<2>().0 {
            pair.swap(0, 1);
        }
        writer.write_image_data(&be).unwrap();
    } else {
        writer.write_image_data(&img.data).unwrap();
    }
    writer.finish().unwrap();
    out
}

pub fn encode_pixels(img: &Image, encode: &Encode, _meta: &Meta) -> Result<Vec<u8>, PixlError> {
    match encode {
        Encode::Png {
            compression,
            filter,
        } => Ok(encode_png_image(img, *compression, *filter)),
        other => panic!("local encode_pixels only writes PNG, not {other:?}"),
    }
}

pub fn decode_png(png_bytes: &[u8]) -> Result<Image, PixlError> {
    let mut decoder = png::Decoder::new(std::io::Cursor::new(png_bytes));
    decoder.set_transformations(png::Transformations::EXPAND);
    let mut reader = decoder.read_info().unwrap();
    let mut buf = vec![0; reader.output_buffer_size().unwrap()];
    let frame = reader.next_frame(&mut buf).unwrap();
    buf.truncate(frame.buffer_size());
    let info = reader.info();
    let channels = match frame.color_type {
        png::ColorType::Grayscale => 1,
        png::ColorType::GrayscaleAlpha => 2,
        png::ColorType::Rgb => 3,
        png::ColorType::Rgba => 4,
        png::ColorType::Indexed => panic!("expanded PNG has no palette"),
    };
    let depth = match frame.bit_depth {
        png::BitDepth::Eight => Depth::Eight,
        png::BitDepth::Sixteen => Depth::Sixteen,
        other => panic!("png bit depth {other:?}"),
    };
    let mut data = buf;
    if depth == Depth::Sixteen && cfg!(target_endian = "little") {
        for pair in data.as_chunks_mut::<2>().0 {
            pair.swap(0, 1);
        }
    }
    Ok(Image {
        width: info.width,
        height: info.height,
        channels,
        depth,
        data,
        meta: Meta::default(),
    })
}

pub fn decode_any(input: InputFormat, bytes: &[u8]) -> Result<Image, PixlError> {
    if input == InputFormat::Png {
        return decode_png(bytes);
    }
    let info = pixl_engine::probe(Source::Bytes(bytes.to_vec())).unwrap();
    let colour = if info.has_icc || info.has_cicp {
        ColorPolicy::Preserve
    } else {
        ColorPolicy::Assign {
            to: ColorSpaceRef::Srgb,
        }
    };
    let sample = match info.depth {
        Depth::Eight => PixelSample::U8,
        Depth::Sixteen => PixelSample::U16,
        Depth::F32 => PixelSample::F32,
    };
    let report = pixl_engine::convert(ConvertRequest {
        source: Source::Bytes(bytes.to_vec()),
        sink: Sink::Bytes,
        input,
        resize: Resize::None,
        resampler: Resampler::Lanczos3,
        pixel: PixelSpec {
            depth: Some(info.depth),
            channels: None,
        },
        encode: Encode::Pixels { sample },
        metadata: MetadataPolicy {
            icc: true,
            ..MetadataPolicy::strip_all()
        },
        color: colour,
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
    })
    .unwrap();
    let data = match report.written {
        Written::Bytes(b) => b,
        Written::File { path, .. } => std::fs::read(path).unwrap(),
    };
    Ok(Image {
        width: info.width,
        height: info.height,
        channels: info.channels,
        depth: info.depth,
        data,
        meta: Meta::default(),
    })
}

pub fn encode_tiff_float(
    img: &Image,
    _compression: TiffCompression,
    _meta: &Meta,
) -> Result<Vec<u8>, PixlError> {
    let mut out = std::io::Cursor::new(Vec::new());
    let mut enc = tiff::encoder::TiffEncoder::new(&mut out).unwrap();
    let values: Vec<f32> = img
        .data
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_ne_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    enc.write_image::<tiff::encoder::colortype::RGB32Float>(img.width, img.height, &values)
        .unwrap();
    Ok(out.into_inner())
}

pub fn pq_eotf(e: f32) -> f32 {
    const M1: f32 = 2610.0 / 16384.0;
    const M2: f32 = 2523.0 / 4096.0 * 128.0;
    const C1: f32 = 3424.0 / 4096.0;
    const C2: f32 = 2413.0 / 4096.0 * 32.0;
    const C3: f32 = 2392.0 / 4096.0 * 32.0;
    let e = e.clamp(0.0, 1.0);
    let p = e.powf(1.0 / M2);
    let num = (p - C1).max(0.0);
    let den = C2 - C3 * p;
    if den <= 0.0 {
        return 10_000.0;
    }
    10_000.0 * (num / den).powf(1.0 / M1)
}
