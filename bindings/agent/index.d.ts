// @xuckless/pixl-agent: the engine's two paths, one package.
//
// The agent path: the edit document (the engine's own JSON), and the tools a
// host registers with its MCP server or chat: look, find and mask, edit,
// verify, export. The human path: auto() and select(), the finders behind
// Auto and click-to-select, without a brain. Nothing is applied and nothing
// is kept between calls.

type Json = Record<string, any>

/** `[x, y, width, height]` as fractions of the frame. */
export type Box = [number, number, number, number]

export type FinderId = 'subject' | 'sky' | 'vegetation' | 'water' | 'hair' | 'face_skin' | 'body_skin' | 'clothes' | 'text' | 'box' | 'point' | 'face_part'

export type Kind = 'stuff' | 'thing'

export interface Problem {
  path: string
  message: string
}

// ---- the agent path: the document ----

/** A named mask's record: the engine's Mask, how it was found and how sure. */
export interface MaskRecord {
  /** The engine's `Mask`, as a layer takes it. */
  mask: Json
  kind: 'plane' | 'polygons' | 'combined'
  /** The plane's PNG in the host's workdir, or null (polygons, a combination). */
  file: string | null
  status: 'pass' | 'unconfirmed' | 'flag'
  found_by: Json | null
  checks: { name: string; result: string; reason?: string }[]
  area: number | null
  bounds: Box | null
}

/**
 * The edit document: the look-bearing fields of a ConvertRequest, verbatim as
 * the engine's serde writes them (null for None), the agent's layers as graph
 * nodes, and the named masks.
 */
export interface EditDocument {
  version: 2
  raw: Json | null
  color: Json | string
  lens: Json | null
  framing: Json | null
  retouch: Json | null
  grade: Json | null
  enhance: Json[] | null
  upscaler: Json | null
  output_sharpen: Json | null
  hdr: Json | null
  sdr: Json | null
  gain_map: Json | string | null
  overlays: Json[] | null
  /** The agent's layers, in painting order. */
  layers: LayerNode[]
  masks: Record<string, MaskRecord>
}

/** An `Adjustment` node of the engine's graph: one of the agent's layers, under a UID it keeps. */
export interface LayerNode {
  uid: string
  name: string
  kind: { Adjustment: { layer: Json; opacity: number; blend: Json } }
  curves: Json[]
  inputs: Json[]
}
/** What `renderPhoto` renders: a `ConvertRequest` and the agent's layers. */
export interface Photo {
  convert: Json
  layers: LayerNode[]
}
/** 'Cpu', or the `gpu` given but for the node kinds named (the engine refuses a kind with no kernel). */
export type Placement = 'Cpu' | { Gpu: { cpu_kinds: string[] } }
export interface Run {
  placement: Placement
  /** A PixlObject of `gpu`; required by a Gpu placement. */
  gpu?: any
  /** A PixlObject of `cache`. */
  cache?: any
  /** Loaded models. */
  sessions?: any[]
  signal?: AbortSignal
}
/** The ConvertRequest fields a document holds. */
export declare const ENGINE_FIELDS: readonly string[]
/** A new document: `color` is required; any other engine field may be given; the rest are null. */
export declare function newDocument(start: Partial<Omit<EditDocument, 'version' | 'layers' | 'masks'>> & { color: EditDocument['color'] }): EditDocument
/** Every problem with a document, each engine field against the engine's schema. */
export declare function checkDocument(document: unknown): Problem[]
/**
 * What renders `document`: its `ConvertRequest` (sink 'Bytes', `inspect` and
 * `measure` null) and the agent's layers. `output` and `host` are the host's (README).
 */
export declare function compile(
  document: EditDocument,
  photo: { source: Json; input: Json | string },
  output: { resize: Json | string; resampler: string; pixel: Json; encode: Json; metadata: Json; dither: Json | string; decode_reduce: Json | null; region: Json | null },
  host: { threads: number; limits: Json | null },
): Photo
/** The engine's `Edit`s, by UID, that make the layers `before` into `after`. */
export declare function layerEdits(before: LayerNode[], after: LayerNode[]): Json[]
/**
 * Render a photo: the engine lowers the request to its graph, the layers go in
 * after the grade, and `taps` read a picture on the way (`graded`: at the
 * photo's size; `shown`: what the file is written from).
 */
export declare function renderPhoto(
  pixl: any,
  photo: Photo,
  run: Run,
  asked: { file: boolean; taps: { name: string; kind: Json; of: 'graded' | 'shown' }[] },
): Promise<{ outputs: Json; objects: Json; size: { width: number; height: number }; image: Buffer | null }>
/** The embedding of `frame` a prompt or phrase segmenter reads (`embeddings` of `engineAdapter`). */
export declare function photoEmbedding(pixl: any, frame: Json, how: { encoder: Json; guide: boolean }, run: Run): Promise<any>

// ---- the agent path: the project ----

/** Any graph of the engine (its `Graph` as JSON), beside the objects its nodes read, by the names a render takes (`stills/…`, `fonts/…`, `audio_sources/…`). */
export interface Project {
  graph: { nodes: Json[]; outputs: { name: string; from: string }[] }
  resources: Record<string, any>
}
/** The engine's `Edit`s applied, all or none: a new project and the edits that undo them. An edit naming a file or model the project does not hold is refused (`NoConsent`). */
export declare function applyToProject(pixl: any, project: Project, edits: Json[]): Promise<{ project: Project; undo: Json[] }>
/** The host's way back: an answer's `data.undo` applied, naming whatever it named before. For the host's undo list only, never for edits from a model. */
export declare function undoInProject(pixl: any, project: Project, undo: Json[]): Promise<{ project: Project; undo: Json[] }>
/** Render one output; `file` is the `EncodeFile` payload a picture is written with, or null for the value. `export_output`'s `data.request` is `asked`. */
export declare function renderProject(
  pixl: any,
  project: Project,
  run: Run & { threads: number; limits: Json | null },
  asked: { output: string; at: Json; span: Json | string; roi: Json | null; scale: Json; file: Json | null },
): Promise<{ value: Json; objects: Json }>

// ---- the agent path: the controls ----

export interface Control {
  /** e.g. 'tone.highlights', 'exposure' (the linear Primary's), 'crop.x'. */
  id: string
  group: 'light' | 'colour' | 'detail' | 'effects' | 'structure' | 'geometry' | 'lens' | 'ai' | 'retouch'
  /** The GradeOp variant, for a grade control. */
  op?: string
  stage?: 'linear' | 'look'
  path?: string[]
  /** The tool that sets it, for a control outside the grade. */
  tool?: string
  kind: 'number' | 'rgb' | 'boolean' | 'curve' | 'choice' | 'json' | 'op'
  unit: string | null
  /** The value that changes nothing, as JSON. */
  identity: unknown
  /** Advisory, from the engine's x-pixl hint; never a limit. */
  typical: [number, number] | null
  step: number | null
  description: string
  /** A whole op written with apply_edits' put_op. */
  whole_op?: boolean
}
/** Every control, from the engine's schema and its x-pixl hints. */
export declare function catalogue(): readonly Control[]
export declare function control(id: string): Control | null

// ---- the agent path: the tools ----

export interface Answer {
  ok: true
  /** One sentence an agent can repeat to the user. */
  summary: string
  data: unknown
  /** The new document, only when the call changed it. */
  document: EditDocument | null
  /** The new project, only when a project's tool changed it; `data.undo` goes back. */
  project: Project | null
  /** What changed: JSON pointers into the document, and `nodes[<uid>]/…` for a layer. */
  changed: string[]
  preview: { image: Buffer; mime: string } | { image: Buffer; mime: string }[] | null
  /** Files written into the host's workdir. */
  files: string[]
  next: { tool: string; why: string }[]
  warnings: string[]
}
export interface Refused {
  ok: false
  error: {
    /** PixlError's code, or the agent path's: InvalidInput, UnknownTool, UnknownMask, MissingModel, MissingProfile, NoConsent, NotFound, OutOfRange, Unsupported. */
    code: string
    /** The engine's field, or the tool input's (a slash path), or null. */
    field: string | null
    message: string
    /** The valid range or set, where one is stated. */
    valid: unknown
  }
  next: { tool: string; why: string }[]
}

/** The host's context for one call (README: every key is the host's; a tool picks none). */
export interface ToolContext {
  pixl: any
  engine: EngineAdapter
  models: { has(id: string): boolean; entry(id: string): Json; ref(id: string, values: Json): Json }
  photo: { source: Json; input: Json | string; info: Json }
  document: EditDocument
  workdir: string
  consent: { full_resolution: boolean }
  settings: {
    host: { threads: number; limits: Json | null; placement: Placement }
    preview: { longest: number; resampler: string; pixel: Json; encode: Json; metadata: Json; dither: Json | string }
    crop: { pixel: Json; encode: Json; metadata: Json; dither: Json | string }
    framing: { orientation: string; rotate_resampler: string; outside: Json | string }
    retouch: { space: Json | string; remove_context: number }
    lens?: Json | null
    scopes?: Json
    raw_noise?: Json | string
    /** The engine's `Measure` of a working picture: `at` 'Working', `domain` 'Linear'. */
    analyze: Json
    export?: { formats: Record<string, Json>; resampler: string; pixel: Json; metadata: Json; dither: Json | string }
  }
  scope?: Scope
  notes?: Note[]
  /** The GPU session a Gpu placement runs on. */
  gpu?: any
  /** A render cache. */
  cache?: any
  /** Loaded models for a render's model steps. */
  sessions?: any[]
  signal?: AbortSignal
}

export interface Tool {
  name: string
  title: string
  description: string
  input_schema: Json
  run(input: Json, ctx: ToolContext): Promise<Answer | Refused>
}
export declare const TOOLS: readonly Tool[]
export declare function tool(name: string): Tool | null
/** What a host registers: each tool's name, title, description and input schema. */
export declare function toolList(set: 'photo' | 'project'): { name: string; title: string; description: string; input_schema: Json }[]
/**
 * Run a tool. A bad input or an engine refusal answers `{ ok: false }`
 * naming its field; a context key the host left out is a TypeError.
 */
export declare function run(name: string, input: Json | null | undefined, ctx: ToolContext): Promise<Answer | Refused>
/**
 * What of an answer goes to the language model: the answer as JSON without
 * `document`, `files`, `data.request` or `data.edits`, the photo's path and the workdir
 * masked; the previews as base64 images.
 */
export declare function forModel(answer: Answer | Refused, ctx: ToolContext): { text: string; images: { data: string; mimeType: string }[] }

// ---- the engine adapter ----

export type Mask = { kind: 'plane'; png: Buffer; file?: string } | { kind: 'polygons'; polygons: Json[] }

export interface EngineAdapter {
  preview(): Promise<{ image: Buffer; mime: string }>
  /** A missing model rejects with `code: 'MissingModel'` (the text finder with neither phrase model's ref). */
  find(how: { finder: FinderId; prompt: string | null; box: Box | null; points?: [number, number][]; threshold: number | null; signal: AbortSignal }): Promise<{
    mask: Mask
    confidence: { value: number; measure: 'certainty' | 'predicted_iou' | 'score' } | null
    bounds: Box | null
    model: string
  }>
  measure(request: { png: Buffer; threshold: number; compare: { png: Buffer; threshold: number }[]; depth: { png: Buffer } | null }): Promise<Json>
  overlay(request: { mask: Mask }): Promise<{ image: Buffer; mime: string }>
  subject(signal?: AbortSignal | null): Promise<{ png: Buffer; threshold: number } | null>
  depth(signal?: AbortSignal | null): Promise<{ png: Buffer } | null>
  tilt(): Promise<Json | null>
}
/** The adapter over `@xuckless/pixl-engine`. Every option is required (README). */
export declare function engineAdapter(
  pixl: any,
  options: {
    /** A `ConvertRequest` whose picture the finders read. */
    frame: Json
    /** A `ConvertRequest` for the overlay's view. */
    preview: Json
    run: Omit<Run, 'sessions' | 'signal'>
    planes: { upsample: Json; png: Json; bounds_at: number | null; plane_longest: number | null }
    refs: Record<string, Json>
    sessions: Record<string, any[]>
    embeddings: Record<string, any>
    prompt: { candidates: Json; activation: string }
    concept: { max_instances: number; activation: string }
    measure: { boundary_tolerance: number; edge_percentile: number; edge_tolerance: number; threads: number }
    overlay: { color: { r: number; g: number; b: number }; opacity: number }
    upright: Json | null
    workdir: string
  },
): EngineAdapter & { rasterRef(mask: Mask): { Png: string } }

// ---- the human path ----

export interface Target {
  label: string
  finder: FinderId
  /** The text finder's phrase, or the face_part finder's part (FACE_PARTS). */
  prompt: string | null
  box: Box | null
  /** The point finder's clicks, `[x, y]` each. */
  points?: [number, number][]
  intent: string
  /** The photo's main subject. */
  subject: boolean
}
/** A target routed (route()): its finders, its kind, the rule that chose them. */
export interface RoutedTarget extends Target {
  kind: Kind
  /** The independent finder the cascade's agreement compares with, or null. */
  partner: FinderId | null
  /** The partner's phrase when the partner is the text finder. */
  partner_prompt: string | null
  /** The ladder's fallback finder, or null for none. */
  fallback: FinderId | null
  route: string
}
export interface Dropped {
  label: string
  reason: string
}

export interface Check {
  name: 'engine' | 'shape' | 'confidence' | 'agreement' | 'depth'
  result: 'pass' | 'fail' | 'not_run'
  /** agreement: the finder compared with. */
  partner?: FinderId
  value?: number | null
  bar?: number | null
  reason?: string
  detail?: string[]
  measure?: string
}
export interface Attempt {
  rung: 'find' | 'threshold' | 'box' | 'fallback'
  result: 'pass' | 'unconfirmed' | 'fail' | 'skipped'
  finder?: FinderId
  prompt?: string | null
  box?: Box | null
  points?: [number, number][]
  threshold?: number | null
  failed?: Check['name'] | null
  error?: string | null
  reason?: string
  /** The box as asked, when it ran off the frame and was clamped. */
  box_clamped_from?: Box
  missing_model?: boolean
}
export interface SceneObject {
  id: string
  label: string
  finder: FinderId
  prompt: string | null
  box: Box | null
  intent: string
  subject: boolean
  kind: Kind
  partner: FinderId | null
  partner_prompt: string | null
  route: string | null
  mask: Mask | null
  bounds: Box | null
  found_by: { finder: FinderId; model: string; prompt: string | null; threshold: number | null } | null
  shape: Json | null
  depth: Json | null
  confidence: { value: number; measure: string } | null
  checks: Check[]
  /**
   * pass: something independent confirmed the mask (agreement); unconfirmed:
   * no real check failed, nothing independent confirmed it (no partner, or it
   * found nothing, or it disagreed): show it as a suggestion, never as
   * "probably fine". flag: no rung passed.
   */
  status: 'pass' | 'unconfirmed' | 'flag'
  attempts: Attempt[]
}
/** The masks auto() found: no edits (the human path proposes masks only). */
export interface Proposal {
  scene: { objects: SceneObject[] }
  flags: { target: string; reason: string; failed: string[] }[]
  unconfirmed: { target: string; reason: string }[]
}

export interface Scope {
  scene: string | null
  camera: string | null
}
export interface Note {
  scope: Scope
  text: string
}

/** The named planes auto() offers, each with the plane finder that says whether the photo holds it. */
export declare const NAMED_PLANES: readonly { label: string; finder: FinderId }[]
/** A plane covering less of the frame than this is not in the photo (the 2026-10-10 control's rule). */
export declare const PRESENT: number

/** The named planes the photo holds, the subject plane, then the typed phrases; each found and checked. */
export declare function auto(args: {
  engine: EngineAdapter
  /** What the user typed to find, each routed; [] for none. */
  phrases: string[]
  find_timeout_ms: number | null
  signal?: AbortSignal
}): Promise<{ proposal: Proposal; plan: { targets: RoutedTarget[] }; dropped: Dropped[] }>
/** One target the user named (a malformed one is a TypeError naming the field), or a routed one. */
export declare function select(args: {
  engine: EngineAdapter
  target: Target | RoutedTarget
  find_timeout_ms: number | null
  signal?: AbortSignal
}): Promise<SceneObject>
/** A name → its finders; null for a label naming a tool. */
export declare function route(name: { label: string; intent: string; subject: boolean }): RoutedTarget | null
export declare function cleanLabel(label: string): string
export declare const CLASSES: ReadonlyArray<{ id: string; plane: FinderId; kind: Kind; keep: 'plane' | 'phrase'; words: string[] }>
export declare function checkTarget(target: unknown): Problem[]
/** A box clamped to the frame, or null when nothing of it is inside. */
export declare function clampBox(box: Box): Box | null
export declare function checkSchema(schema: Json, value: unknown): Problem[]

export declare function notesFor(notes: Note[], scope: Scope): string[]


/** The cascade's bars per kind, measured by Pass 115's B1 (README "The checks"); predicted_iou unmeasured. */
export declare const BARS: Readonly<Record<Kind, Json>>
export declare const THRESHOLDS: Readonly<Record<string, [number | null, number | null]>>
export declare const FINDERS: Json[]
export declare const FACE_PARTS: Readonly<Record<string, string[]>>
