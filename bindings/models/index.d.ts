// The models PIXL ships and where an installed one is. See index.js.

export type Json = { [key: string]: unknown }

export interface ModelFile {
  name: string
  /** Upstream URL, for a file published elsewhere… */
  url?: string
  /** …or this repository's release asset. */
  release?: string
  sha256: string
  bytes: number
  /**
   * A graph's free input dimensions by name, in the graph's order (Pass 95c).
   * Fix them in `session.dimensions` (from a `Fixed` tile, batch 1) for
   * CoreML's `static_shapes`; `[]` when the graph has none a name can fix.
   */
  dimensions?: string[]
  /** On-demand models: where a host downloads the file; `null` while the file is not hosted. */
  hosted?: string | null
  /** A file the model reads beside its graphs (a tokenizer's vocabulary), shared through `support`. */
  support?: boolean
}

export interface ModelEntry {
  id: string
  title: string
  role: 'upscale' | 'denoise' | 'deblur' | 'restore' | 'segment' | 'inpaint' | 'depth' | 'faces' | 'raw-denoise' | 'demosaic'
  ship: boolean
  /** The content version of `package`. */
  version: string
  package: string
  files: ModelFile[]
  licence: { spdx: string; text: string; holder: string; also?: string }
  upstream: { repo: string; commit?: string; onnx: string; weights?: string }
  /** What is known about the training data's own terms. */
  caveat: string
  /** What the engine's tests measured. */
  measured: string
  /** Which engine type `ref` is. */
  kind: 'upscaler' | 'enhancer' | 'segmenter' | 'prompt_segmenter' | 'concept_segmenter' | 'inpainter' | 'raw_denoiser' | 'demosaicker' | 'face_detector' | 'face_landmarker'
  /**
   * The only values a host may give this entry's `{ $host }` keys, one set per
   * level the model was trained for (pixl-enhance-v1: `conditioning` and
   * `tiling`). Pass one level's values to `ref()`; the engine cannot tell an
   * untrained setting from a trained one.
   */
  levels?: ModelLevel[]
  /** The engine request type with `{ $file }` and `{ $host }` holes; see `ref()`. */
  ref: Json
}

/** One trained setting of a model with `levels`. */
export interface ModelLevel {
  level: number
  /** Its name, for a host's menu. */
  name: string
  /** What it removes, in words. */
  what: string
  /** The enhancer's `conditioning`, for `ref()`'s `conditioning` key. */
  conditioning: unknown[]
  /** The enhancer's `tiling`, for `ref()`'s `tiling` key (its seams were measured at this tiling). */
  tiling: unknown
}

/** A model offered as a download, never bundled (the roster's `on_demand`). */
export interface OnDemandEntry extends Omit<ModelEntry, 'package'> {
  /** Every file a host must fetch, support files resolved. */
  files: ModelFile[]
  /** Their total size, to show before downloading. */
  bytes: number
  /** The licence texts to keep beside the files: `LICENSE`, and `LICENSE-<name>` for a second. */
  licence_texts: { name: string; path: string }[]
  /** The NOTICE to keep beside the files (for the SAM License, its redistribution clauses quoted). */
  notice: string
  status: string
}

/** What a host fills in: the runtime, the provider and session, and per-model numbers. */
export interface HostValues {
  runtime_library?: string
  provider?: unknown
  session?: { threads: number; optimisation: string; deterministic: boolean; intra_op_spinning: boolean; dimensions: { name: string; value: number }[]; cpu_arena: boolean }
  /** DRUNet: `{ Stated: { value: σ/255 } }` or `{ MeasuredNoise: { gain } }`. */
  noise?: unknown
  /** FBCNN with QF: `{ Stated: { value: 1 − quality/100 } }`. */
  quality?: unknown
  /** pixl-enhance-v1: one entry of its `levels`' `conditioning`, never another value. */
  conditioning?: unknown[]
  /** pixl-enhance-v1: the same level's `tiling`. */
  tiling?: unknown
  [key: string]: unknown
}

export interface Where {
  /** Where the model's files are, instead of its installed package. */
  dir?: string
  /** Module resolution paths for finding the installed package. */
  paths?: string[]
}

export declare class PixlModelsError extends Error {
  code: 'UnknownModel' | 'UnknownFile' | 'ModelNotInstalled' | 'ModelVersionMismatch' | 'MissingHostValue' | 'OnDemandModelNeedsDir'
  detail: unknown
}

/** This package's directory (the licence texts are in `licences/`). */
export declare const dir: string
/** Every shipped model. */
export declare function manifest(): ModelEntry[]
/** Every on-demand model; `ref`, `path` and `directory` resolve one only with `{ dir }`. */
export declare function onDemand(): OnDemandEntry[]
/** A model's NOTICE text. */
export declare function notice(entry: ModelEntry | OnDemandEntry): string
/** The directory holding model `id`'s files. */
export declare function directory(id: string, where?: Where): string
/** The absolute path of one of model `id`'s files (its first by default). */
export declare function path(id: string, file?: string, where?: Where): string
/** Model `id`'s engine request type, every hole filled. */
export declare function ref(id: string, host: HostValues, where?: Where): Json
