// The engine's request and report model as it crosses the boundary: the serde
// shape of the Rust types (externally tagged enums,
// snake_case fields). These are deliberately loose for now; precise types will
// be generated from the Rust definitions so there stays exactly one model.
// See pixl-engine/src/request.rs for the authoritative fields.

export type Json = { [key: string]: unknown }

/** What `buildInfo()` says of the loaded addon (E69). */
export type BuildInfo = {
  engine: string
  binding: string
  /** The commit it was built from, or `'unknown'` when the build could not tell. */
  commit: string
  /** Changes to tracked files when the build script last ran; `null` when not known. */
  dirty: boolean | null
  /** `'release'` only for release.yml's builds. */
  kind: 'release' | 'development'
  /** Cargo features compiled in: `'enhance'`, `'gpu'`, `'vendored'`. */
  features: string[]
}

/** Give bytes as the object `source` instead, and leave the field out of the request. */
export type Source = { Path: string } | { Bytes: number[] }
export type Sink = { Path: string } | 'Bytes'

/**
 * The largest picture a request may decode or make (`limits` on every
 * request that decodes). A picture past either bound is refused with
 * `PixlError { code: 'TooLarge' }` before its pixels are allocated.
 */
export type Limits = { max_pixels: number; max_side: number }

export type ConvertRequest = Json & {
  /** Left out when the file is attached as `source`. */
  source?: Source
  sink: Sink
  /**
   * The source's format, as `probe` names it. `'MasterCache'` renders from a
   * master cache: send the request you send for the original, with the
   * cache as `source`. A cache that no longer matches the request rejects
   * with `PixlError { code: 'StaleCache' }`: make it again with
   * `encode: { MasterCache: { effort, threads } }`.
   */
  input: string
  limits?: Limits | null
  /**
   * A JPEG decoded at 1/2, 1/4 or 1/8 of its size by libjpeg-turbo's scaled
   * IDCT (0.21.0, OBS-1): `input: 'Jpeg'`, or a camera format's JPEG preview
   * under `raw: 'EmbeddedPreview'`. The frame is `ceil(w / d) × ceil(h / d)`
   * (`frame_width`/`frame_height` in the report). Rejected as
   * `InvalidRequest` naming `decode_reduce` for every other decoder, a DNG's
   * preview, a bitmap preview, a lossless JPEG, `enhance[0]: JpegReconstruct`,
   * the bitstream repacks, a master cache and `gain_map: { Apply }`. Absent
   * or `null` decodes at full size.
   */
  decode_reduce?: DecodeReduce | null
  /**
   * Output a plane instead of the picture, or (`Beside`) with it. Every
   * plane is one grey channel (0 nothing, full scale all). The mask
   * inspections take any colour policy (0.21.0, E39). `Beside` (E38) renders
   * the picture as with `inspect: null` and returns the plane in
   * a second output of the render.
   */
  inspect?: Inspect | null
  /**
   * A measurement of this render's own pixels, returned as
   * the measurement output of the render; omitted or `null` measures nothing.
   */
  measure?: Measure | null
}
/**
 * `ConvertRequest.measure`: what to measure, on the
 * buffer `at` names: `'Working'`, the float buffer before the egress
 * (`domain: 'Linear'` only). `'Output'` is refused by `measure.at`; measure
 * the written file with a `DecodeFile` and a `Measure` node.
 */
export type Measure = Json & {
  at: 'Output' | 'Working'
  domain: 'Encoded' | 'Linear'
  /**
   * E76 (0.21.0): the scopes of the buffer measured; omitted or `null`
   * measures none. A waveform's `columns` is checked against the output's
   * width (after `resize`) before the render.
   */
  scopes?: ScopeSpec | null
}

// ── Inspection (0.21.0: QualifierKey, GamutWarning, Beside) ─────────────────

/**
 * A colour space as the engine names one (`ColorSpaceRef`): a built-in
 * space, or an ICC profile's bytes as an array of numbers.
 */
export type ColorSpaceRef =
  | 'Srgb'
  | 'LinearSrgb'
  | 'DisplayP3'
  | 'AdobeRgb'
  | 'Rec2020'
  | 'PixlRgb'
  | 'LinearPixlRgb'
  | 'Rec2100Pq'
  | 'Rec2100Hlg'
  | 'GenericGray22'
  | { Icc: number[] }

/** A grade's plane, as the inspection of the same name outputs it. */
export type MaskProbe =
  | { LayerMask: { layer: number } }
  | { GroupMask: { layer: number; group: number } }
  /** The n-th Qualifier's key in the layer, a group's own counted in place. */
  | { QualifierKey: { layer: number; qualifier: number } }
export type Inspect =
  | { LayerMask: { layer: number } }
  | { GroupMask: { layer: number; group: number } }
  | { QualifierKey: { layer: number; qualifier: number } }
  | { Headroom: { stops: number } }
  /**
   * The grade's input as a GpuFrame. `pixel.channels` is honoured (E61):
   * 4 adds an opaque alpha, 3 drops one, either expands grey.
   */
  | 'GradeInput'
  /**
   * Soft proofing (E22): `clamp(ΔE2000(pixel, to's rendition of it) / scale,
   * 0, 1)` on the working buffer before the egress. `to` is a colour space
   * (`'Srgb'`, `{ Icc: number[] }`, …), never PQ/HLG; SDR renders only.
   */
  | {
      GamutWarning: {
        to: ColorSpaceRef
        intent: 'Perceptual' | 'RelativeColorimetric' | 'Saturation' | 'AbsoluteColorimetric'
        black_point_compensation: boolean
        scale: number
      }
    }
  /** The picture, and `mask`'s plane as a second output, in floats: another depth is refused by `inspect.depth`. */
  | { Beside: { mask: MaskProbe; depth: 'F32' } }

// ── The GPU (Pass 116f) ─────────────────────────────────────────────────────

/** `'Metal'` on macOS, `'Vulkan'` on Windows and Linux. */
export type GpuBackend = 'Metal' | 'Vulkan'
export type GpuAdapter = 'HighPerformance' | 'LowPower'
/** What `gpu` opens. */
export type GpuSpec = { backend: GpuBackend; adapter: GpuAdapter }
export type GpuSample = 'F16' | 'F32'
/**
 * The shape of a `GpuFrame`: the `inspect: 'GradeInput'` render's size, its
 * `encode: { Pixels: { sample } }` and whether it kept an alpha channel.
 */
export type GpuFrameSpec = { width: number; height: number; sample: GpuSample; alpha: boolean }

/**
 * One check of the pixels between two stages. `op` is the grade field just
 * checked (`'grade.layers[0].stages[1].ops[2]'`, a layer's composite
 * `'grade.layers[0]'`), `null` outside the grade. `check_us` is in
 * microseconds, the one µs field in a report.
 */
export type CheckReport = {
  stage: string
  op: string | null
  samples: number
  check_us: number
}
/**
 * What a RAW develop does with a DNG's OpcodeList1 and OpcodeList2, each
 * `'Apply'` or `'Skip'` (the value maps run either way): `dng_opcodes` on
 * `{ Develop: … }` and `{ Scene: … }`, required. A required opcode PIXL does
 * not run rejects with `PixlError { code: 'InvalidRequest' }` naming
 * `raw.dng_opcodes.list1` or `list2`.
 */
export type DngOpcodes = { list1: 'Apply' | 'Skip'; list2: 'Apply' | 'Skip' }
/**
 * One opcode of a DNG's OpcodeList1 or OpcodeList2 and what the develop did
 * with it, or of OpcodeList3 and whether `dngLensCorrection` carries it.
 */
export type DngOpcodeLine = {
  list: number
  index: number
  id: number
  name: string
  optional: boolean
  preview_may_skip: boolean
  ran: boolean
  detail: string
  /** `[top, left, bottom, right]` in the list's image, when it has one. */
  area: [number, number, number, number] | null
}
/**
 * What a master cache says about itself. `source_sha256` is the original's:
 * the engine cannot check a cache belongs to it, so key caches by it.
 */
export type MasterCacheInfo = {
  engine_version: string
  source_sha256: string
  source_bytes: number
  input: string
  width: number
  height: number
  channels: number
  /** The request fields a render is held to. */
  fields: string[]
  /** The original's decoder turned the frame upright. */
  decoded_upright: boolean
}
/** What a DNG PIXL wrote holds, and what it left out. */
export type DngWritten = {
  compression: string
  width: number
  height: number
  samples_per_pixel: number
  floating_point: boolean
  white_level: number[]
  black_repeat: number[]
  baseline_exposure: number
  matrices: string[]
  preview: boolean
  thumbnail: boolean
  original_embedded: boolean
  maker_note: boolean
  opcode_lists: number
  notes: string[]
}
/**
 * What a DNG says about itself (`SourceInfo.dng`). OpcodeList1 and 2 run
 * as `raw.dng_opcodes` says; OpcodeList3 is stated with its parameters.
 */
export type DngInfo = {
  version: string
  compression: string
  linear: boolean
  floating_point: boolean
  baseline_exposure: number
  has_forward_matrix: boolean
  opcodes1: number[]
  opcodes2: number[]
  opcodes3: number[]
  /**
   * OpcodeList3's opcodes with their parameters (`params` is the serde form
   * of the engine's `DngOpcodeParams`, e.g. `{ WarpRectilinear: { planes,
   * centre } }`; `null` with `problem` for one PIXL does not read).
   */
  opcode_list3: DngOpcode[]
  /**
   * Where the developed frame and OpcodeList3's image lie in the stored
   * image, in photosites; `null` when the tags that say so do not read.
   */
  geometry: DngGeometry | null
}
export type DngGeometry = {
  stored_width: number
  stored_height: number
  /** OpcodeList3's image, the demosaiced active area. */
  active_area: MaskBounds
  /** `DngCrop::Best`'s frame; `null` when it is the active area. */
  default_crop: MaskBounds | null
  /** The half-size develop's cell. */
  cell: { size: number; x: number; y: number } | null
  /** Each stored plane's colour (0 red, 1 green, 2 blue), in the file's order. */
  plane_colours: number[]
  /** IFD0's Orientation, which the develop turns the frame by. */
  orientation: number
}
/**
 * A `RawMode`: `'EmbeddedPreview'`, `{ Develop: {…} }` or `{ Scene: {…} }`.
 * `Scene.mosaic_denoise` is required (0.19.0): `null`, or `{ model, noise }`
 * with `noise` `{ Stated: { k, sigma2 } }`, `'DngNoiseProfile'`, `'Measured'`,
 * `'MeasuredFloor'` (`Measured`'s line with `sigma2` also read from the
 * frame's darkest flat tiles; the same `k`, the caller's choice) or
 * `'MeasuredGreenFloor'` (`MeasuredFloor` read from green alone, its line
 * told to red and blue: a Bayer frame is refused only when green has no
 * line; 0.21.0)
 * and `model` the roster's `pmrid` ref. `Scene.demosaic` is required
 * (0.19.0): `'Classic'` (0.18.0's PPG / Markesteijn), `'Ahd'` (AHD with
 * Hirakawa & Parks's median, for a Bayer `raw_cfa` only), or `{ Model: ref }`
 * with the roster's `demosaicnet-bayer` or `demosaicnet-xtrans` ref, chosen
 * by the source's `raw_cfa`.
 */
export type RawMode = Json
/**
 * `dngLensCorrection`'s answer: the correction OpcodeList3 states, for
 * `ConvertRequest.lens` once `outside` and `resampler` are named (`null`
 * when it states nothing to correct), and one line per opcode (`list` 3,
 * `ran` when the suggestion carries it).
 */
export type DngLensSuggestion = { lens: LensCorrection | null; lines: DngOpcodeLine[] }
export type DngOpcode = {
  id: number
  name: string
  version: string
  optional: boolean
  preview_may_skip: boolean
  params: Json | null
  problem: string | null
}
/**
 * E76 (0.21.0): what scopes to measure, each omitted (or `null`) or its
 * stated grid, at least one named. Also `ConvertRequest.measure.scopes`.
 */
export type ScopeSpec = {
  /**
   * `columns` 1..=65536 and at most the sampled frame's width
   * (`⌈width / stride⌉`, the output's width in a convert); `levels`
   * 2..=65536; columns × levels ≤ 2²⁴.
   */
  waveform?: { columns: number; levels: number; planes: 'Luma' | 'Channels' | 'LumaAndChannels' } | null
  /** `size` 2..=1024; `extent` the half-width of the Cb and Cr axes in the domain's units (0.5 holds every encoded colour). */
  vectorscope?: { size: number; matrix: 'Bt601' | 'Bt709' | 'Bt2020Ncl'; extent: number } | null
  /** `size` 2..=1024 over u′, v′ in 0..=0.65; needs `domain: 'Linear'`. */
  chromaticity?: { size: number } | null
}
/**
 * E76: the grids, each a `Float64Array` of whole counts (sums of weights,
 * rounded once), row-major with row 0 at the bottom of the vertical axis:
 * a waveform's `[level * columns + column]` (level 0 black), a
 * vectorscope's `[crRow * size + cbColumn]` (row 0 at Cr = −extent), a
 * chromaticity's `[vRow * size + uColumn]` (row 0 at v′ = 0).
 */
export type ScopeReport = {
  waveform: {
    columns: number
    levels: number
    luma: Float64Array | null
    /** One per colour channel (R, G, B; one for grey): side by side, a parade. */
    channels: Float64Array[]
  } | null
  vectorscope: { size: number; counts: Float64Array; outside: number } | null
  chromaticity: { size: number; counts: Float64Array; outside: number; undefined: number } | null
}
/** `focus` and `phash` (a 16-hex-digit string) are `null` unless asked for; `scopes` too. */
export type ImageStats = Json & { scopes: ScopeReport | null }
/**
 * `rawNoise`'s request (0.21.0): the RAW, the area a `Scene` develop with
 * the same `crop` and `dng_opcodes` reads, and how its noise is read
 * (`'Measured'`, `'MeasuredFloor'`, `'MeasuredGreenFloor'` or
 * `'DngNoiseProfile'`; `Stated` is refused by `noise`).
 */
export type RawNoiseRequest = {
  source: Source
  crop: 'None' | 'ActiveArea' | 'Best'
  dng_opcodes: Json
  noise: 'Measured' | 'MeasuredFloor' | 'MeasuredGreenFloor' | 'DngNoiseProfile'
  threads: number
  limits: Limits | null
}
/** One plane's line, as a develop's `noise_planes` holds it. */
export type MosaicPlaneNoise = { plane: string; k: number; sigma2: number; fit: Json | null }
/** Each plane's line, or why it has none (`unread`): the call is not refused for it. */
export type RawNoiseReport = {
  cfa: 'Bayer' | 'XTrans'
  area: { x: number; y: number; width: number; height: number }
  noise_from: string
  planes: { plane: string; noise: MosaicPlaneNoise | null; unread: string | null }[]
  read_ms: number
}
/** A plane `measureMask` reads: a 16-bit greyscale PNG, or floats with their size. */
export type PlaneInput =
  | { Png16: Buffer }
  | { F32: { width: number; height: number; data: Float32Array } }
export type MaskPlane = { plane: PlaneInput; threshold: number }
export type MaskMeasureRequest = {
  mask: MaskPlane
  compare: MaskPlane[]
  boundary_tolerance: number
  depth: { plane: PlaneInput; edge_percentile: number; edge_tolerance: number } | null
  threads: number
  limits: Limits | null
}
export type MaskMeasureReport = Json & {
  width: number
  height: number
  shape: Json
  compare: Json[]
  depth: Json | null
}
export type BenchmarkRequest = Json & { cases: Json[]; repeats: number; budgets: Json }
/** `runtime_version` is null when no case was an ONNX model. */
export type BenchmarkReport = Json & { cases: Json[]; runtime_version: string | null }
export type FaceOutlines = Json & {
  /** The subject's left eye: on the image's right of a face looking at the camera. */
  left_eye: Json
  right_eye: Json
  left_brow: Json
  right_brow: Json
  lips: Json
  inner_mouth: Json
  oval: Json
}
export type Face = Json & {
  /** `[x, y, width, height]` in frame pixels. */
  bounds: number[]
  score: number
  keypoints: number[][]
  crop: Json | null
  landmarks: number[][] | null
  outlines: FaceOutlines | null
  blendshapes: { name: string; score: number }[] | null
}
export type FaceReport = Json & {
  faces: Face[]
  frame_width: number
  frame_height: number
  candidates: number
  detector: string
  landmarker: string | null
  blendshapes: string | null
}
export type SegmentPlane = Json & {
  name: string
  tensor: string
  /** The plane's classes on the tensor's axis, summed (the request's `indices`). */
  indices: number[]
  /** The request's `quantity`, echoed: 'Coverage', 'Depth' (larger farther) or 'Disparity' (larger nearer). */
  quantity: 'Coverage' | 'Depth' | 'Disparity'
  /** 16-bit greyscale PNG, plane_width × plane_height: a `Buffer`, never JSON. */
  png: Buffer
  coverage: number
  raw_min: number
  raw_max: number
  clamped: number
  /** With `bounds_at`: the rectangle holding every sample at or above it, frame pixels. */
  bounds: MaskBounds | null
}
export type SegmentReport = Json & {
  planes: SegmentPlane[]
  frame_width: number
  frame_height: number
  /** Every plane's size: the frame's, or `plane_longest`'s. */
  plane_width: number
  plane_height: number
  /** The rectangle of the frame the model was shown (the `region`, or the whole frame), frame pixels. */
  shown: MaskBounds
  /** The plane pixels that rectangle covers; every sample outside it is 0. */
  shown_in_plane: MaskBounds
  model_load_ms: number
  /** Present when the segmenter ran on a caller's `ModelSession`: how long the call waited for it. */
  session_wait_ms: number | null
}
/**
 * A CoreML compile cache the host owns (OBS-4), on
 * `{ CoreMl: { units, format, static_shapes, low_precision_gpu, cache } }`.
 * `dir` is an existing, writable, absolute directory; `sha256` the model
 * file's SHA-256 (the roster's), verified against the file at every load.
 * Each load compiles into `<dir>/<sha256>-<16 hex>`, keyed by everything that
 * changes the compile, so a re-weighted model never reuses a stale compile.
 * `cache: null` compiles at every load.
 */
export type CoreMlCache = { dir: string; sha256: string }
/** What a load did with its CoreML cache: the keyed subdirectory and whether an earlier compile was there. */
export type CoreMlCacheUse = { key: string; path: string; existed: boolean; hash_ms: number }
export type CoreMlProvider = {
  CoreMl: {
    units: 'All' | 'CpuAndNeuralEngine' | 'CpuAndGpu' | 'CpuOnly'
    format: 'MlProgram' | 'NeuralNetwork'
    static_shapes: boolean
    low_precision_gpu: boolean
    cache: CoreMlCache | null
  }
}
/**
 * Which model runs, and on whose runtime. `Client` (a model on the host's own
 * runtime) is Rust's alone for now: a request naming one is refused by the
 * field that names it, since no call here makes its session.
 */
export type ModelRef = { Onnx: OnnxModel } | { Client: { id: string; version: string } }
/** The model that ran, as every report names it. */
export type ModelRan =
  | { Onnx: { file: string; provider: CoreMlProvider | Json | string; runtime_version: string } }
  | { Client: { id: string; version: string } }
/** Which model exactly: a file by its SHA-256 (lowercase hex), or a client's by the words it states. */
export type ModelIdentity = { File: { sha256: string } } | { Client: { id: string; version: string } }
/** An ONNX file, and where and how it runs. */
export type OnnxModel = {
  model_path: string
  runtime_library: string
  /** `'Cpu'`, a `CoreMlProvider`, `{ Cuda: { device } }` or `{ DirectMl: { device } }`. */
  provider: CoreMlProvider | Json | string
  session: {
    threads: number
    optimisation: string
    deterministic: boolean
    /** Whether ONNX Runtime's intra-op workers spin after a run (`session.intra_op.allow_spinning`); false lets an idle host sleep. Never changes a sample. */
    intra_op_spinning: boolean
    /** Free input dimensions fixed by name before the session is built (empty: as the graph has them). */
    dimensions: { name: string; value: number }[]
    /** ONNX Runtime's CPU memory arena, for every provider (Pass 130). true keeps a run's largest working memory until the session drops (ONNX Runtime's default); false frees it after each run (SAM 3's encoder: about 9 GB resident against 3.6 GB). Never changes a sample. */
    cpu_arena: boolean
  }
}
export type EmbeddingProvenance = {
  /** The encoder; a decoder names the one it pairs with the same way. */
  encoder: ModelIdentity
  frame_width: number
  frame_height: number
  orientation: string
  lens_applied: boolean
  model_space: string
  grid_width: number
  grid_height: number
  content: { x: number; y: number; width: number; height: number }
  tensors: { name: string; shape: number[] }[]
  guide: boolean
}
export type PromptEmbeddingReport = Json & {
  model: ModelRan
  decode_ms: number
  hash_ms: number
  model_load_ms: number
  session_wait_ms: number | null
  model_ms: number
}
export type PromptSegmentRequest = Json & {
  decoder: Json
  prompt: {
    rect: { x: number; y: number; width: number; height: number } | null
    points: { at: { x: number; y: number }; label: 'Foreground' | 'Background' }[]
  }
  candidates: 'All' | 'HighestPredictedIou' | { Index: number }
  activation: string
  upsample: Json
  bounds_at: number | null
  png: Json
  threads: number
  /** As `SegmentRequest.plane_longest`: a live box's mask at a preview's size. */
  plane_longest?: number | null
}
export type PromptPlane = Json & {
  candidate: number
  predicted_iou: number
  /** 16-bit greyscale PNG, plane_width × plane_height: a `Buffer`, never JSON. */
  png: Buffer
  coverage: number
  bounds: MaskBounds | null
  logits_width: number
  logits_height: number
  /** The decoder's raw answer: pass it back as `maskInput`. */
  logits: Float32Array
}
export type PromptSegmentReport = Json & {
  planes: PromptPlane[]
  frame_width: number
  frame_height: number
  fed: { x: number; y: number; label: number }[]
  mask_input: boolean
  model_load_ms: number
  session_wait_ms: number | null
  model_ms: number
  /** Every plane's size: the frame's, or `plane_longest`'s. */
  plane_width: number
  plane_height: number
}
/** SAM 3's concept prompt (`segmentConcept`): every instance of `prompt.text`. */
export type ConceptSegmentRequest = Json & {
  text_encoder: {
    model: Json
    /** CLIP's bpe_simple_vocab_16e6.txt.gz. */
    tokenizer_path: string
    context_length: number
    tokens: string
    attention_mask: string | null
    outputs: string[]
  }
  decoder: Json
  prompt: {
    text: string
    exemplars: { rect: { x: number; y: number; width: number; height: number }; positive: boolean }[]
  }
  /** Keep instances scoring at least this (SAM 3's own processor: 0.5). */
  min_score: number
  max_instances: number
  activation: string
  upsample: Json
  bounds_at: number | null
  png: Json
  threads: number
  plane_longest?: number | null
}
export type ConceptInstance = Json & {
  query: number
  /** sigmoid(logit) × sigmoid(presence). */
  score: number
  detection: number
  rect: { x: number; y: number; width: number; height: number }
  /** 16-bit greyscale PNG: a `Buffer`, never JSON. */
  png: Buffer
  coverage: number
  bounds: MaskBounds | null
}
export type ConceptSegmentReport = Json & {
  instances: ConceptInstance[]
  presence: number
  queries: number
  tokens: number[]
  frame_width: number
  frame_height: number
  plane_width: number
  plane_height: number
  model_ms: number
  text_ms: number
}
export type SourceInfo = Json & {
  /**
   * The orientation (EXIF values 1–8, 0 for none) still to apply to the decoded
   * frame. 1 for a HEIF whose `irot`/`imir` the decoder applied and for a RAW
   * (every call develops it upright; `width`/`height` are its upright frame);
   * the file's own value is then `exif_orientation`.
   */
  orientation: number
  /** The EXIF Orientation tag as the file states it; informational. */
  exif_orientation: number
  /**
   * A RAW's colour filter array when PIXL demosaics it (0.19.0): which
   * learned demosaic fits `raw.demosaic: { Model }`. `null` for another
   * filter, a linear DNG, or a source that is not RAW.
   */
  raw_cfa: 'Bayer' | 'XTrans' | null
  dng: DngInfo | null
  /** Present when the file is a master cache (`input` is then `'MasterCache'`). */
  master_cache: MasterCacheInfo | null
  /**
   * A RAW's embedded previews (0.21.0, OBS-1), in the order
   * `raw: 'EmbeddedPreview'` tries them: the first `decodable` one is the
   * frame it makes, at the upright size stated. Size a preview thumbnail's
   * `resize` from it, not from the sensor's `width`/`height`. Empty for any
   * other format.
   */
  raw_previews: RawPreview[]
  /**
   * A RAW's camera as PIXL's camera database knows it: which versions hold
   * it (`raw.colour: { Pixl: { version } }` develops with them; any other
   * version is refused by `raw.colour`, naming the camera). `null` for a
   * file that is not a RAW, or names no camera.
   */
  camera_colour: CameraColourInfo | null
}
/** How far `decode_reduce` reduces a JPEG's decode: 1/2, 1/4 or 1/8 per side. */
export type DecodeReduce = 'Half' | 'Quarter' | 'Eighth'
/** How a RAW's embedded preview is stored. */
export type RawPreviewFormat = 'Jpeg' | 'Bitmap' | 'JpegXl' | 'Other'
/**
 * One embedded preview of a RAW (`SourceInfo.raw_previews`, 0.21.0), read
 * from the container without decoding a pixel.
 */
export type RawPreview = {
  format: RawPreviewFormat
  /** The upright frame `raw: 'EmbeddedPreview'` makes of it (turned by `orientation`). */
  width: number
  height: number
  /** The EXIF orientation (1–8) the preview is turned by. */
  orientation: number
  /** Its stored length in the file. */
  bytes: number
  /**
   * `raw: 'EmbeddedPreview'` accepts it before decoding (a camera JPEG whose
   * header parses, an 8-bit grey or RGB bitmap with all its bytes, a DNG
   * preview whose colour is described); one that is not is passed over.
   */
  decodable: boolean
  /** `decode_reduce` can read it: a camera format's JPEG preview, not lossless (never a DNG's). */
  reducible: boolean
}
export type CameraColourInfo = {
  /** Whose names: LibRaw's (a camera format) or the DNG's own Make and Model. */
  form: 'LibRaw' | 'Exif'
  make: string
  model: string
  /** Every version of the database that holds the camera, oldest first; empty for none. */
  pixl_versions: number[]
  /** The camera as the newest of those versions names it. */
  pixl_camera: string | null
  /**
   * The white the camera balanced for, through the newest version's
   * calibrations (`as_shot_white` is through the file's own): where a
   * host's temperature and tint start under `Pixl`.
   */
  as_shot_white: Json | null
}
/**
 * e.g. `{ LinearDng: { compression: { Lossless: { predictor: 1 } } } }`, `{ Dng: { … } }`.
 * `Dng.compression` is `'Uncompressed'`, `'Lossless'` (LJ92) or
 * `{ JxlLossless: { effort: 1–9, interleave: 1 | the CFA's repeat (2 Bayer, 6 X-Trans) } }`:
 * lossless JPEG XL tiles (DNG 1.7), read back by PIXL's DNG reader only.
 * Use `interleave: 1` for files other readers must open: the interleaved
 * layout is not yet checked against an Adobe-written file. `Dng.predictor`
 * is unused under JxlLossless but still held to 1–7.
 */
export type Encode = Json

export type Rgb = { r: number; g: number; b: number }
export type GradeSpace =
  | 'LinearWorking'
  | { Encoded: { space: Json | string; intent: string; black_point_compensation: boolean } }
export type WhiteBalance = { temperature_kelvin: number; tint: number }
/**
 * A ProfileHueSatMap or ProfileLookTable: value slowest, then hue, then
 * saturation; each entry `[hue shift °, saturation scale, value scale]`.
 */
export type HueSatTable = {
  hue_divisions: number
  sat_divisions: number
  val_divisions: number
  entries: [number, number, number][]
}
export type TableEncoding = 'Linear' | 'Srgb'
/**
 * A DNG camera profile (`.dcp`) as `readCameraProfile` reads it and a request
 * states it: `raw.colour = { Dcp: profile }` (0.21.0, E21). `camera` is a
 * `CameraProfile` (as `{ Stated: … }` takes it, `analog_balance` null).
 * The tables run in `RawMode::Scene`'s develop after the camera matrix; the
 * tone curve on an SDR `Master` with `look: 'Colorimetric'`.
 * `unique_camera_model` is for the host to compare with `probe`'s camera;
 * `baseline_exposure_offset` (stops) is the host's to add to its exposure.
 */
export type DcpProfile = {
  name: string | null
  unique_camera_model: string | null
  calibration_signature: string | null
  copyright: string | null
  camera: Json
  hue_sat_maps: HueSatTable[]
  hue_sat_map_encoding: TableEncoding
  look_table: HueSatTable | null
  look_table_encoding: TableEncoding
  tone_curve: [number, number][] | null
  baseline_exposure_offset: number
}
export type LensCorrection = Json
export type Framing = Json
export type Transform = {
  vertical: number
  horizontal: number
  rotate: number
  focal: number
  aspect: number
  scale: number
  offset: { x: number; y: number }
}
export type GuideLine = { from: { x: number; y: number }; to: { x: number; y: number } }
export type MaskBounds = { x: number; y: number; width: number; height: number }
/** What a region render covered; `short_by` is how far its margin fell short of `reach.pixels`. */
/** Whose channels lateral CA moves and an RGB flat-field gains: the frame's primaries, or a developed RAW's camera planes. */
export type ChannelPlanes = 'Frame' | 'Camera'
export type LateralCaReport = Json & {
  lateral_ca: Json
  red_points: number
  blue_points: number
  red_before_px: number
  red_after_px: number
  blue_before_px: number
  blue_after_px: number
}
export type HealSourceReport = Json & {
  source_offset: { x: number; y: number }
  offset_x_px: number
  offset_y_px: number
  score: number
  ring_pixels: number
  candidates: number
  frame_width: number
  frame_height: number
}
export type UprightReport = Json & {
  transform: Transform
  frame_width: number
  frame_height: number
  segments_found: number
  vertical: GuideLine[]
  horizontal: GuideLine[]
}
export type LensReport = Json & {
  canvas_width: number
  canvas_height: number
  frame: { x: number; y: number; width: number; height: number }
  outside_pixels: number
  lines: string[]
}

/**
 * Where a raster's pixels come from: a mask's `Raster.source`, a depth
 * range's `depth.Raster`, an overlay's `source`, a flat-field's `plane`.
 * The key names the format (never sniffed; other bytes are refused by the
 * key's field, e.g. `overlays[0].source.Tiff`). Every format reads 8- or
 * 16-bit integer samples exactly as stored, so the same pixels as a PNG, a
 * one-page TIFF (any compression; uncompressed is the cheap one) or a
 * lossless JPEG XL render the same bytes. A float sample, a multi-page TIFF,
 * a RAW container's TIFF (DNG, NEF, …) and a file the decoder cannot read
 * (cut short, animated, 16-bit float) are refused as `InvalidRequest` by the
 * variant's field. (0.21.0: `Tiff`, `TiffBytes`, `Jxl`, `JxlBytes`.)
 *
 * A request crosses this boundary as JSON, so a `…Bytes` variant becomes an
 * array of numbers — a 24 MP plane is then a hundred megabytes of text
 * parsed element by element. From Node, write the file and pass its path:
 * `{ Png: "/path/to/mask.png" }`, `{ Jxl: "/path/to/mask.jxl" }`. A depth
 * range's map is the same:
 * `{ DepthRange: { depth: { Raster: { Tiff: "/path/to/depth.tif" } }, … } }`.
 */
export type RasterRef =
  | { Png: string }
  | { PngBytes: number[] }
  | { Tiff: string }
  | { TiffBytes: number[] }
  | { Jxl: string }
  | { JxlBytes: number[] }



/**
 * `{ Strokes: BrushStrokes }`, a mask component's shape (E36, 0.21.0): brush
 * strokes as vectors, rasterised at the frame's own size. Flow is per
 * stroke and a stroke never builds up over itself; strokes combine by
 * screen; pressure scales a dab's flow. An eraser is a stroke in a
 * `Subtract` component. Every field is required.
 */
export type BrushStrokes = { strokes: BrushStroke[] }
export type BrushStroke = {
  /** At least one, in the order laid down. */
  dabs: Dab[]
  /** `0..=1` of a dab's radius, the falloff from its edge inward; `0` is hard. */
  softness: number
  /** `0..=1`, the stroke's strength. */
  flow: number
}
export type Dab = {
  /** Fractions of the frame, `-1..=2`. */
  x: number
  y: number
  /** `(0, 1]` of the frame's shorter side. */
  radius: number
  /** `0..=1`, a scale on the stroke's flow at this dab (`1` for a mouse). */
  pressure: number
}

// ── The master (ColorPolicy::Master), 0.18.0 ────────────────────────────────

/**
 * `color: { Master: … }`: the engine's own path from any source to an SDR or
 * HDR output. Every field is required; `float` and `companion` are new in
 * 0.18.0.
 */
export type Master = {
  headroom: boolean
  peak: MasterPeak
  /** Required exactly when `headroom` is true, `null` otherwise. */
  ceiling: Ceiling | null
  reach: MasterReach
  look: 'Colorimetric' | { Pixl: { version: number } }
  /** What a float sink (F32 TIFF, `Pixels` F16/F32) receives. */
  float: MasterFloat
  /** A second, small 8-bit Display P3 picture of the same render. */
  companion: SdrCompanion | null
}
export type MasterPeak = 'Measured' | { Nits: number }
export type MasterReach = 'Measured' | { Stated: number }
/**
 * The HDR output's ceiling. `Display` takes the display's SDR white and
 * peak in cd/m², as the host reads them (the engine never probes a
 * display), and resolves to `203 · peak / white`.
 */
export type Ceiling =
  | 'Peak'
  | { Nits: number }
  | { Display: { white_nits: number; peak_nits: number } }
/**
 * `'LinearPixlRgb'`: the working space (headroom on), or Display P3 floats
 * with the sRGB curve (headroom off), as in 0.17.0.
 * `'ExtendedLinearDisplayP3'`: linear Display P3, 1.0 = SDR white, values up
 * to the ceiling over white with headroom on (H under `Display`), 0..1 with
 * it off; CICP 12/8. macOS EDR takes it as it is; a `float16` canvas needs
 * the sign-preserving sRGB curve applied by the host first.
 */
export type MasterFloat = 'LinearPixlRgb' | 'ExtendedLinearDisplayP3'
export type SdrCompanion = {
  longest_side: number
  resampler: 'Nearest' | 'Bilinear' | 'CatmullRom' | 'Lanczos3'
}

// ── Curves and primaries (0.21.0: E19, E71, E72, E75, E78) ──────────────────

/** A curve's control points, `x` strictly increasing (at least two). */
export type Curve = { points: { x: number; y: number }[] }

/**
 * `GradeOp.Curves`. Every field is optional (missing or `null` = that
 * curve is the identity); all of them missing is refused.
 * - `hue_vs_luma` (0.21.0, E71): `x` = hue/360, `y` a luminance move in
 *   **stops** (0 the identity), every channel × `2^(y·w)`, `w` =
 *   smoothstep(0, 0.25, HSV saturation) so neutrals are untouched. Periodic:
 *   make the first and last `y` equal.
 * - `saturation_vs_saturation` (0.21.0, E72): `x` = HSV saturation in
 *   `0..=1`, `y` a saturation multiplier (1 the identity).
 * The hue and saturation curves read one key (the pixel's in-gamut HSV hue
 * and saturation after the tonal curves) and run hue→sat, sat→sat,
 * hue→hue, hue→luma.
 */
export type Curves = {
  master?: Curve | null
  red?: Curve | null
  green?: Curve | null
  blue?: Curve | null
  luma_vs_saturation?: Curve | null
  hue_vs_saturation?: Curve | null
  hue_vs_hue?: Curve | null
  hue_vs_luma?: Curve | null
  saturation_vs_saturation?: Curve | null
  refine_saturation?: number | null
}

/**
 * How far a `ParametricCurve` slider at ±1 moves its region (0.21.0, E19,
 * required): `'HalfGap'` is the curve as it ran before 0.21.0 (half the
 * room to the neighbouring point); `{ Range: r }` moves it by `r` of the
 * whole `0..=1` range, `r` in `(0, 0.5]` (0.25 for a 17-point slider
 * curve's reach), held monotone and inside the pinned ends.
 */
export type CurveReach = 'HalfGap' | { Range: number }

/** `GradeOp.ParametricCurve`. Sliders `-1..=1`; `reach` is required since 0.21.0. */
export type ParametricCurve = {
  shadows: number
  darks: number
  lights: number
  highlights: number
  splits: { low: number; mid: number; high: number }
  reach: CurveReach
}

/**
 * `GradeOp.LumaPrimary` (0.21.0, E78): a master (Y) lift/gamma/gain moving
 * luminance alone, and its luminance mix. `mix` 1 moves luminance only (hue
 * and saturation kept); 0 is the per-channel lift/gamma/gain (the bytes of
 * a `Primary` with the same value on each channel). `gamma` > 0, `mix`
 * `0..=1`. `(0, 1, 1)` is the identity.
 */
export type LumaPrimary = { lift: number; gamma: number; gain: number; mix: number }

/**
 * `GradeOp.GainBalance` (0.21.0, E75): temperature and tint as one gain per
 * channel on the stage's values as they stand, for an encoded stage beside
 * the primaries (a grading panel's Temp/Tint). The gains take the white of
 * `temperature_kelvin`/`tint` (the `WhiteBalance` locus, 1667–25000 K,
 * ±0.1 Δuv) to 6504 K in the stage's primaries; `hold_luminance` keeps a
 * grey's luma. Refused in a stage whose primaries PIXL does not know (an
 * ICC profile) and on one channel.
 */
export type GainBalance = { temperature_kelvin: number; tint: number; hold_luminance: boolean }

// ── Adjustment smoothing (0.18.0, Pass 94a) ─────────────────────────────────

/**
 * `smoothing` on Dehaze, HslBands, PerceptualHsl, Tone, Qualifier, ColorGrade,
 * LogWheels (0.21.0) and Vibrance: optional; missing or `null` = none (the op as it always ran).
 * The op's change is smoothed where the picture is flat and kept across
 * edges; which part is fixed per op and named in its report line (Tone,
 * Qualifier, ColorGrade, LogWheels, Vibrance: luminance and chroma; Dehaze: chroma,
 * held in range; the HSL ops: they decide on smoothed chroma).
 * - `radius`: 0.001–0.1 of the frame's shorter side.
 * - `strength`: 0–1. 0 smooths nothing.
 * Render without it while a slider drags and with it on release (about
 * 2.6–3.3× the bare op).
 */
export type AdjustmentSmoothing = { radius: number; strength: number }

/**
 * `base` on Tone: optional; missing or `null` = none (the op as it always
 * ran). The bands' weights read the luma smoothed by an edge-keeping
 * filter, so texture keeps its contrast under a strong highlights or
 * shadows move. A method (0.19.2, Pass 118a; 0.19's bare `{ radius,
 * epsilon }` is refused):
 * - `Guided` (0.19.0, Pass 106b): `radius` 0.001–0.1 of the frame's shorter
 *   side, `epsilon` 1e-4–1 in the stage's luma squared. Cheap; halos beside
 *   large edges. Refused on `grade_device: 'Gpu'` by `….base`.
 * - `LocalLaplacian` (recommended): `radius` 0.001–0.1 of the shorter side
 *   (the coarsest scale), `sigma` 0.01–1 in the stage's luma (a step larger
 *   is an edge), `spacing` sigma/8–sigma (the levels' step). About an
 *   eighth of the guided base's halo; runs on the GPU too (Pass 118b).
 *   Recommended: radius 0.05, sigma 0.1, spacing 0.05.
 */
export type ToneBase =
  | { Guided: { radius: number; epsilon: number } }
  | { LocalLaplacian: { radius: number; sigma: number; spacing: number } }

// ── Log grading spaces and log wheels (0.21.0, E73/E74) ─────────────────────

/**
 * The log grading spaces, as a `ColorSpaceRef` (a grade stage's
 * `{ Encoded: { space, intent, black_point_compensation } }`, a blend's or
 * a mask's `space`, `AddColor`/`Fill`'s `space`). Entered from the working
 * space and left for it by their published formulas (intent and black
 * point compensation change nothing there):
 * - `'AcesCct'`: ACES AP1 at the ACES white (Bradford from D65), the
 *   ACEScct curve. 18% grey 0.4135884, white 0.5547945, 0 → 0.0729055.
 * - `'DavinciIntermediate'`: DaVinci Wide Gamut, D65, the DaVinci
 *   Intermediate curve. 18% grey 0.336043, white 0.513837.
 * - `'PixlLog'`: PixlRGB (no matrix), the models' log curve (gain 64,
 *   peak 8), unclamped. 18% grey 0.405, white 0.669, 8× white 1.
 * Grading only: refused as `color.to` (every policy) and `sdr.to`. In a log
 * stage a curve may place points above 1; WhiteBalance, a parametric
 * curve, a paint-overlay vignette and the display-range blend modes are
 * refused; `grade_device: 'Gpu'` refuses the stage by its `space`.
 */
export type LogSpace = 'AcesCct' | 'DavinciIntermediate' | 'PixlLog'

/**
 * `{ LogWheels: LogWheels }`, a grade op (E74). Per pixel, with `y` the
 * stage's luma (the space's luma weights over its own values, unclamped)
 * and `t = transition`:
 * `w_s = 1 − smoothstep(low − t, low + t, y)`,
 * `w_h = smoothstep(high − t, high + t, y)`, `w_m = 1 − w_s − w_h`, and
 * each channel gains `offset + midtone + w_s (shadow − midtone) +
 * w_h (highlight − midtone)`. Equal wheels are exactly an offset; every
 * field at zero is the identity. Every field is required (`smoothing` may
 * be `null`). Refused in linear light (`'LinearWorking'`, `LinearSrgb`,
 * `LinearPixlRgb`, `LinearDisplayP3`); accepted in any other encoded stage,
 * meant for a log one. Refused by field: a non-finite number,
 * `transition < 0`, `low_range + transition > high_range − transition`
 * (named `….high_range`), a non-neutral wheel on one channel.
 */
export type LogWheels = {
  shadow: Rgb
  midtone: Rgb
  highlight: Rgb
  offset: Rgb
  low_range: number
  high_range: number
  transition: number
  smoothing: AdjustmentSmoothing | null
}

// ── Looks (0.21.0, E41–E44) ─────────────────────────────────────────────────

/**
 * `{ Halation: Halation }` (E41): a coloured glow spread around the
 * highlights. `amount` 0–1 (0 is the identity); `threshold` and `softness`
 * 0–1 on the effects' tone `l` (the knee); `radius` 0.001–0.1 of the frame's
 * shorter side (the glow's σ); `color` (each ≥ 0) stated in `space`, moved
 * into the stage's space as AddColor's is. Runs in a linear stage (the glow
 * is light) or an encoded one (the glow is added to encoded values). Reads
 * `3r` pixels around a pixel (`r` the box radius in its report line), which
 * a region's reach counts.
 */
export type Halation = {
  amount: number
  threshold: number
  softness: number
  radius: number
  color: Rgb
  space: Json | string
}

/**
 * Where a Bloom's light comes from: `'All'` mixes a blurred copy back
 * (a Pro-Mist: a flat field keeps its level); `{ Highlights: { threshold,
 * softness } }` adds the blurred highlights (a glow).
 */
export type BloomSource = 'All' | { Highlights: { threshold: number; softness: number } }

/**
 * `{ Bloom: Bloom }` (E42), on Halation's kernel. `amount` 0–1 (0 is the
 * identity); `radius` 0.001–0.1 of the shorter side; `color` the warmth
 * (white for none), stated in `space`. Linear or encoded stage, reach and
 * CPU only as Halation.
 */
export type Bloom = {
  amount: number
  radius: number
  source: BloomSource
  color: Rgb
  space: Json | string
}

/**
 * How strong the grain is at each tone `l`: `'Midtones'` is 4l(1 − l)
 * (0.20.0's grain), `{ Curve: { points: [{ x, y }, …] } }` the caller's
 * monotone curve, `x` 0–1, `y` the weight 0–2.
 */
export type GrainResponse = 'Midtones' | { Curve: { points: { x: number; y: number }[] } }

/** A colour grain beside the luminance grain: `amount` 0–1 (0 none), `size` 1–4 × the grain's cell. */
export type ChromaGrain = { amount: number; size: number }

/**
 * `{ Grain: Grain }`. 0.21.0 (E43): `response` and `chroma` are required;
 * `response: 'Midtones', chroma: { amount: 0, size: 1 }` is 0.20.0's grain
 * byte for byte. A `chroma.amount` above 0 is refused on one channel.
 */
export type Grain = {
  amount: number
  size: number
  roughness: number
  seed: number
  response: GrainResponse
  chroma: ChromaGrain
}

/** Density's eight band weights, each −1–1. */
export type DensityBands = {
  red: number
  orange: number
  yellow: number
  green: number
  aqua: number
  blue: number
  purple: number
  magenta: number
}

/**
 * `{ Density: Density }` (E44): a colour darkened in proportion to its
 * ICtCp chroma (one stop at chroma 0.25 for `amount` × band 1), Ct and Cp
 * kept, so it reads denser rather than greyer. `amount` −1–1 (0 is the
 * identity); refused on one channel. Any stage. CPU only.
 */
export type Density = { amount: number; bands: DensityBands }
