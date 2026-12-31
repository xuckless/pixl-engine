import type { BuildInfo, Json } from './types'

export * from './types'

/** One of the engine's error variants; `code` names it, `detail` is the serialised error. */
export declare class PixlError extends Error {
  readonly name: 'PixlError'
  readonly code:
    | 'Io'
    | 'InvalidRequest'
    | 'FormatMismatch'
    | 'Decode'
    | 'Unsupported'
    | 'EncoderUnavailable'
    | 'Encode'
    | 'Metadata'
    | 'Color'
    | 'Model'
    | 'Grade'
    | 'NotImplemented'
    /** The call's `AbortSignal` aborted before it finished; nothing was written. */
    | 'Cancelled'
    /** A picture the request would decode or make is larger than its `limits` allow. */
    | 'TooLarge'
    /** A render from a master cache that no longer matches: `detail.StaleCache.field` names what changed. Make the cache again. */
    | 'StaleCache'
    /**
     * A check between stages found pixels that are not numbers (or an alpha
     * outside 0–1): `detail.Invariant.stage` names the stage, and its
     * `detail` text leads with the grade field (`grade.layers[0].stages[1].ops[2]: …`)
     * when an op made them. Keep the user's edit and tell them which
     * adjustment it was; never retry with the op dropped.
     */
    | 'Invariant'
    /** Thrown by `require()` when the compiled addon is not this package's release. */
    | 'VersionMismatch'
    /** Thrown by `bundledRuntime()` when this install carries no ONNX Runtime. */
    | 'RuntimeNotBundled'
  readonly detail: unknown
}

/** The version of the engine compiled into the loaded addon. */
export declare function engineVersion(): string
/** The version of this binding, the package's own. */
export declare function bindingVersion(): string
/** The versions, commit, kind and cargo features of the loaded addon. */
export declare function buildInfo(): BuildInfo
/** Whether this addon runs models. */
export declare function hasEnhance(): boolean
/** Whether this addon renders on a GPU. */
export declare function hasGpu(): boolean

/**
 * One thing that is not JSON: a graph, a font, a sound, a loaded model, a GPU
 * session, a cache, a cancel token. A call makes them and later calls take
 * them. Its native memory is invisible to V8's collector: `close()` one that
 * is done with. A call already using it keeps it until it ends.
 */
export declare class PixlObject {
  private constructor()
  /** `'a graph'`, `'a font'` and so on, as refusals say it. */
  get kind(): string
  get closed(): boolean
  close(): void
  /** Stops the calls holding this cancel token; refused for another kind. */
  cancel(): void
  /** Whether this cancel token has been cancelled. */
  get cancelled(): boolean
  /** The steps those calls have counted: read it from a timer. */
  get progress(): { done: number; total: number }
}

/** What crosses beside a request: files and raw samples as `Uint8Array`s (a `Buffer` is one), a sound's samples as a `Float32Array`. */
export type Given = { [name: string]: PixlObject | Uint8Array | Float32Array | null | undefined }
/** What a call made, under names the next call takes. */
export type Made = { [name: string]: PixlObject | Buffer | Float32Array }
export type Reply<R = any> = { report: R; objects: Made }
export type CallOptions = {
  /** Cancels the call: it rejects with `PixlError { code: 'Cancelled' }` once the engine has stopped. */
  signal?: AbortSignal | null
}

/**
 * Make one of the engine's calls by its name, off this thread. The names, the
 * requests and the objects each takes are in docs/engine/bindings.md.
 */
export declare function call<R = any>(name: string, request: Json, objects?: Given, options?: CallOptions): Promise<Reply<R>>
/** `call` on this thread, which waits for it: for calls that compute a little (`snap_point`, `apply_edits`). */
export declare function callSync<R = any>(name: string, request: Json, objects?: Given): Reply<R>
/** A token for the object `cancel` of any number of calls. */
export declare function cancelToken(): PixlObject

type Call = <R = any>(request: Json, objects?: Given, options?: CallOptions) => Promise<Reply<R>>
export declare const probe: Call
export declare const convert: Call
export declare const transcode: Call
export declare const suggestEncode: Call
export declare const readCameraProfile: Call
export declare const dngLensCorrection: Call
export declare const lensFrame: Call
export declare const framingCrop: Call
export declare const uprightFromLines: Call
export declare const whiteBalanceFromPixel: Call
export declare const graph: Call
export declare const graphJson: Call
export declare const nodePorts: Call
export declare const applyEdits: Call
export declare const render: Call
export declare const parity: Call
export declare const extent: Call
export declare const hitTestBounds: Call
export declare const hitTestExact: Call
export declare const snapCandidates: Call
export declare const snapPoint: Call
export declare const layout: Call
export declare const layoutEdits: Call
export declare const expandCanvasEdits: Call
export declare const tokenEdits: Call
export declare const instantiateComponent: Call
export declare const resetOverrides: Call
export declare const pushOverridesToMain: Call
export declare const detachInstance: Call
export declare const graphFromConvert: Call
export declare const graphFromDocument: Call
export declare const graphFromComp: Call
export declare const graphFromTimeline: Call
export declare const exportManifest: Call
export declare const graphFromPsd: Call
export declare const graphFromGif: Call
export declare const graphFromTiff: Call
export declare const graphFromEps: Call
export declare const graphFromPdf: Call
export declare const graphFromAi: Call
export declare const graphFromSvg: Call
export declare const graphFromLottie: Call
export declare const graphFromGltf: Call
export declare const exportLottie: Call
export declare const still: Call
export declare const pixels: Call
export declare const font: Call
export declare const pool: Call
export declare const cache: Call
export declare const cacheUsed: Call
export declare const cacheClear: Call
export declare const cachePin: Call
export declare const cacheUnpin: Call
export declare const gpu: Call
export declare const gpuFrame: Call
export declare const textureFrame: Call
export declare const model: Call
export declare const embedding: Call
export declare const embeddingBytes: Call
export declare const segmentPrompt: Call
export declare const segmentConcept: Call
export declare const benchmark: Call
export declare const strokeBegin: Call
export declare const strokeStamp: Call
export declare const strokeImage: Call
export declare const strokeFinish: Call
export declare const sound: Call
export declare const soundSamples: Call
export declare const readFlac: Call
export declare const writeFlac: Call
export declare const compileAudio: Call
export declare const bounce: Call

/** What a key or a controller did, `at` frames into the block it is given with. */
export type AudioEvent = {
  at: number
  channel: number
  kind: { NoteOn: { key: number; velocity: number } } | { NoteOff: { key: number } } | { Bend: { semitones: number } } | 'AllOff'
}

/**
 * Plays a program from `compileAudio`, block by block on this thread. It is
 * no audio thread: keep enough blocks ahead of the device (an `AudioWorklet`
 * fed through a shared ring), or bounce.
 */
export declare class AudioPlayer {
  /** `program` is used up. Stopped, at frame 0. */
  constructor(program: PixlObject)
  play(): void
  /** The arrangement's notes are released; live ones and tails go on. */
  stop(): void
  /** Moves to a timeline frame. */
  seek(at: number): void
  setLoop(start: number, end: number): void
  clearLoop(): void
  /**
   * Plays `program` from the next block, fading over `fade` frames; units of
   * the same id keep their state. Refused while the last swap still fades.
   */
  swap(program: PixlObject, fade: number): void
  get playing(): boolean
  get position(): number
  get latency(): number
  get channels(): number
  /** The next `frames` frames, interleaved by `channels`. */
  process(
    frames: number,
    given?: { input?: Float32Array; inputChannels?: number; events?: AudioEvent[] },
  ): Float32Array
}

/**
 * The ONNX Runtime this package carries for this platform: the library's
 * absolute path, its release, and the execution providers compiled into it
 * (`cpu` and `coreml` on macOS, `cpu` and `directml` on Windows). Whether a
 * provider works on this machine is `benchmark`'s question. Throws
 * `PixlError { code: 'RuntimeNotBundled' }` for a build that carries none.
 * Inside an Electron `app.asar` it points into `app.asar.unpacked`.
 */
export declare function bundledRuntime(): { library: string; version: string; providers: string[] }
/** `bundledRuntime().library`: the path to pass as `ModelRef.runtime_library`. */
export declare function runtimeLibraryPath(): string
