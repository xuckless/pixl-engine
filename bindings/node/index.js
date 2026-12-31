// PIXL's C interface for Node. docs/engine/bindings.md lists the calls.
import { createRequire } from "node:module";

import { ABI_VERSION, ENUMS } from "./generated.js";

const native = createRequire(import.meta.url)("./build/pixl.node");

const abi = native.abiVersion();
if (abi !== null && abi !== ABI_VERSION) {
  throw new Error(`libpixl has ABI ${abi}, this package was generated for ${ABI_VERSION}`);
}

/** A refusal or a failure, in the engine's own words. */
export class PixlError extends Error {
  constructor({ code, message, detail }) {
    super(message);
    this.name = "PixlError";
    this.code = code;
    this.detail = detail;
  }

  /** The request field an `InvalidRequest` names. */
  get field() {
    return this.detail.InvalidRequest?.field;
  }
}

const refused = (field, detail) =>
  new PixlError({
    code: "InvalidRequest",
    message: `${field}: ${detail}`,
    detail: { InvalidRequest: { field, detail } },
  });

// A decoder answers on this thread, so `callSync` must neither ask one nor wait
// for a call that is asking one.
const sources = new WeakSet();
let asking = 0; // calls in flight that hold a frame source

const asks = (objects) => Object.values(objects).some((o) => sources.has(o));

// JSON.stringify writes NaN and the infinities as null, which means "absent".
const encode = (request) =>
  JSON.stringify(request, (_, value) => {
    if (typeof value === "number" && !Number.isFinite(value)) {
      throw refused("request", "holds a number that JSON cannot");
    }
    return value;
  });

function open({ ok, json, objects }) {
  const report = JSON.parse(json);
  if (!ok) throw new PixlError(report);
  return { report, objects };
}

const make = (run, name, request, objects) =>
  run(name, encode(request), Object.keys(objects), Object.values(objects));

/**
 * Makes call `name` on this thread, to its end. Refused when it holds a frame
 * source, or holds any object while a call with one is pending.
 */
export function callSync(name, request = {}, objects = {}) {
  if (asks(objects)) {
    throw refused("frame_sources", "the decoder answers on this thread, which callSync holds: use call");
  }
  if (asking && Object.keys(objects).length) {
    throw refused("call", "a call with a frame source is pending and may hold these objects: use call");
  }
  return open(make(native.callSync, name, request, objects));
}

/**
 * `callSync` on a worker thread. Aborting `signal` cancels a call that takes a
 * `cancel` object, which then rejects once the engine has stopped; any other
 * call runs to its end.
 */
export async function call(name, request = {}, objects = {}, { signal } = {}) {
  signal?.throwIfAborted();
  let given = objects;
  let abort;
  if (signal && native.callCancels(name)) {
    given = objects.cancel ? objects : { ...objects, cancel: callSync("cancel").objects.cancel };
    abort = () => native.cancel(given.cancel);
    signal.addEventListener("abort", abort);
  }
  const held = asks(given) ? 1 : 0;
  asking += held;
  try {
    return open(await make(native.call, name, request, given));
  } finally {
    asking -= held;
    if (abort) signal.removeEventListener("abort", abort);
  }
}

/** The library's release, such as "0.24.0"; `null` for one that does not say. */
export const version = native.version;
/** A `Uint8Array` (a file, raw samples) or a `Float32Array` as an object; copied. */
export const object = native.object;
/** A copy of a bytes or a floats object's data; `null` for another kind. */
export const data = native.data;
/** Asks the calls holding this cancel token to stop; `false` for another kind. */
export const cancel = native.cancel;
/** The steps those calls have done and laid out; `null` for another kind. */
export const progress = native.progress;

/**
 * `decode(ticks, timescale)` as the object a call takes as
 * `frame_sources/<key>`. It returns `{planes, strides}` of the frame shown at
 * that time, at once, or throws the reason. `spec` is `{width, height, layout,
 * colour, duration}`. A decoder that holds its own source is never let go.
 */
export function frameSource(spec, decode) {
  const { width, height, layout } = spec;
  const { sizes } = callSync("frame_planes", { layout, width, height }).report;
  const made = open(native.frameSource(encode(spec), decode, sizes)).objects.frame_source;
  sources.add(made);
  return made;
}

/** What an event is, by name. */
export const EventKind = Object.freeze(
  Object.fromEntries(
    Object.entries(ENUMS.PixlEventKind).map(([name, value]) => [name.slice("PixlEvent".length), value]),
  ),
);

/** The program inside the object `compile_audio` made, once; `null` when it is gone. */
export const takeProgram = native.programTake;

/** Plays programs block by block: stopped, at frame 0, when made. */
export class Player {
  #raw;

  /** Takes `program`, which no other player can then take. */
  constructor(program) {
    this.#raw = native.playerNew(program);
  }

  play() {
    native.play(this.#raw);
  }

  stop() {
    native.stop(this.#raw);
  }

  /** To timeline frame `at`. */
  seek(at) {
    native.seek(this.#raw, at);
  }

  /** Plays `start..end` over and over; `false` when `end` is not past `start`. */
  loop(start, end) {
    return native.loop(this.#raw, start, end);
  }

  clearLoop() {
    native.clearLoop(this.#raw);
  }

  /** The timeline frame the next block starts at. */
  get position() {
    return native.playerState(this.#raw).position;
  }

  /** Frames the sound comes out late by. */
  get latency() {
    return native.playerState(this.#raw).latency;
  }

  get channels() {
    return native.playerState(this.#raw).channels;
  }

  /**
   * Plays `program` from the next block, fading over `fade` frames. `false`
   * when it was not taken, and is still the caller's to give again.
   */
  swap(program, fade) {
    return native.swap(this.#raw, program, fade);
  }

  /** The program the last swap replaced, once faded out; `null` until then. */
  retired() {
    return native.retired(this.#raw);
  }

  /**
   * The next block into `output`, interleaved by `channels`; its length says how
   * many frames. `events` are `{at, kind, value, channel, key}`, `at` in frames
   * into the block. `input` is as many frames of `inputChannels`. `false`, with
   * `output` silent, for events the engine refuses.
   */
  process(output, events = [], input = null, inputChannels = 0) {
    return native.process(this.#raw, input, inputChannels, events, output);
  }
}
