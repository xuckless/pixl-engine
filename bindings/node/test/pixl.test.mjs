// Run with `node --expose-gc --test`, after build.mjs.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { fileURLToPath } from "node:url";

import { FUNCTIONS } from "../generated.js";
import {
  call,
  callSync,
  data,
  EventKind,
  frameSource,
  object,
  Player,
  progress,
  takeProgram,
} from "../index.js";

const JPEG = fileURLToPath(new URL("../../../tests/images/jpeg_test.jpeg", import.meta.url));
const source = { source: { Path: JPEG } };

const convert = (width, height) => ({
  ...source,
  sink: "Bytes",
  input: "Jpeg",
  resize: { Exact: { width, height } },
  resampler: "Lanczos3",
  pixel: { depth: null, channels: null },
  encode: { Png: { compression: "Fast", filter: "NoFilter" } },
  metadata: { exif: false, icc: true, xmp: false, iptc: false },
  colour: "Preserve",
  raw: null,
  decode_reduce: null,
  upscaler: null,
  grade: null,
  dither: "None",
  hdr: null,
  sdr: null,
  gain_map: null,
  threads: 2,
  limits: null,
  framing: null,
  region: null,
  inspect: null,
  overlays: null,
  enhance: null,
  lens: null,
  retouch: null,
  output_sharpen: null,
  measure: null,
});

test("a file is probed, converted and probed again", async () => {
  // The fixture is 6000×4000.
  const probed = await call("probe", source);
  assert.deepEqual([probed.report.width, probed.report.height], [6000, 4000]);

  const made = await call("convert", convert(48, 32));
  const again = callSync("probe", {}, { source: made.objects.file });
  assert.deepEqual([again.report.input, again.report.width, again.report.height], ["Png", 48, 32]);
  assert.deepEqual([...data(made.objects.file).subarray(1, 4)], [..."PNG"].map((c) => c.charCodeAt(0)));
});

test("a refusal names its field", async () => {
  const silent = () => object(new Float32Array(4));
  const cases = [
    ["no such call", "nothing", {}, {}, "call"],
    ["an unknown field", "probe", { ...source, extra: 1 }, {}, "request"],
    ["a number JSON cannot hold", "probe", { x: NaN }, {}, "request"],
    ["the engine's own field", "sound", { rate: 0, channels: 1, start: { ticks: 0, timescale: 1 } },
      { samples: silent() }, "rate"],
    ["an object it does not take", "probe", source, { graph: silent() }, "graph"],
  ];
  for (const [name, verb, request, objects, field] of cases) {
    const wanted = { name: "PixlError", code: "InvalidRequest", field };
    await assert.rejects(call(verb, request, objects), wanted, name);
    assert.throws(() => callSync(verb, request, objects), wanted, name);
  }
});

test("a handle of another kind is a TypeError", () => {
  assert.throws(() => data({}), TypeError);
  assert.throws(() => callSync("graph_json", {}, { graph: {} }), TypeError);
  assert.throws(() => object(new Int16Array(1)), TypeError);
});

test("calls are cancelled", async () => {
  const token = callSync("cancel").objects.cancel;
  assert.equal(progress(token).done, 0);

  const early = AbortSignal.abort();
  await assert.rejects(call("convert", convert(48, 32), {}, { signal: early }), { name: "AbortError" });

  // Aborted while it runs: 24 megapixels are still being worked on.
  const later = new AbortController();
  const running = call("convert", convert(5999, 3999), { cancel: token }, { signal: later.signal });
  later.abort();
  await assert.rejects(running, { name: "PixlError", code: "Cancelled" });
});

test("bytes and floats cross as copies", () => {
  for (const given of [new Uint8Array([0, 1, 255]), new Float32Array([0, -0.5, 1.5]), new Uint8Array(0)]) {
    const held = object(given);
    const back = data(held);
    assert.deepEqual(back, given);
    back.fill(9);
    assert.deepEqual(data(held), given);
  }
  // A view of part of a buffer crosses as that part.
  assert.deepEqual(data(object(new Uint8Array([1, 2, 3, 4]).subarray(1, 3))), new Uint8Array([2, 3]));
  assert.equal(data(callSync("cancel").objects.cancel), null);
});

test("a player plays the program it is given", () => {
  const samples = new Float32Array([0.25, -0.25, 0.5, -0.5, 0.125, -0.125, 0, 0]);
  const start = { ticks: 0, timescale: 1 };
  const sound = callSync("sound", { rate: 48000, channels: 2, start }, { samples: object(samples) });
  const uid = "0".repeat(31) + "1";
  const graph = {
    nodes: [{ uid, name: "src", kind: { AudioSource: { key: "src", window: null } }, curves: [], inputs: [] }],
    outputs: [{ name: "out", from: uid }],
  };
  const compile = () => {
    const { objects } = callSync(
      "compile_audio",
      {
        output: "out",
        tempo: { changes: [{ beat: 0, bpm: 120 }] },
        config: { rate: 48000, channels: 2, block: 64, max_samples: 1 << 20 },
      },
      { graph: callSync("graph", { graph }).objects.graph, "audio_sources/src": sound.objects.sound },
    );
    return objects.program;
  };

  const compiled = compile();
  const program = takeProgram(compiled);
  assert.equal(takeProgram(compiled), null);
  const player = new Player(program);
  assert.throws(() => new Player(program), TypeError);
  assert.deepEqual([player.channels, player.position, player.latency], [2, 0, 0]);

  player.play();
  const output = new Float32Array(8);
  assert.equal(player.process(output), true);
  output.forEach((s, i) => assert.ok(Math.abs(s - samples[i]) < 1e-6, `sample ${i}: ${s}`));
  assert.equal(player.position, 4);
  player.seek(1);
  assert.equal(player.position, 1);
  assert.equal(player.loop(3, 3), false);
  assert.equal(player.loop(0, 4), true);
  player.clearLoop();

  // 1024 events are the most a block takes.
  const off = { at: 0, kind: EventKind.NoteOff, value: 0, channel: 0, key: 60 };
  for (const [events, taken] of [[Array(1024).fill(off), true], [Array(1025).fill(off), false],
    [[{ ...off, kind: 4 }], false]]) {
    output.fill(1);
    assert.equal(player.process(output, events), taken, `${events.length} of kind ${events[0].kind}`);
    if (!taken) assert.deepEqual(output, new Float32Array(8));
  }
  assert.throws(() => player.process(output, [{ at: 0 }]), TypeError);
  assert.throws(() => player.process(new Float32Array(3)), TypeError);
  assert.throws(() => player.process(output, [], output, 2), TypeError);

  const next = takeProgram(compile());
  assert.equal(player.swap(next, 2), true);
  assert.throws(() => player.swap(next, 2), TypeError);
  assert.equal(player.retired(), null);
  player.process(output);
  assert.notEqual(player.retired(), null);
  player.stop();
});

// The graph and the values of bindings/c/tests/codec.c: NV12 grey of luma
// 50 + second in, P010 out, where an 8-bit video code is a quarter of the
// 10-bit one.
const W = 6;
const H = 4;
const STRIDE = 16;
const layout = (planes, sample) => ({
  Yuv: { planes, sample, range: "Limited", matrix: "Bt709", alpha: "None" },
});
const QUARTER = { CbCr: { chroma: { Yuv420: { siting: "Left" } } } };
const SPEC = {
  width: W,
  height: H,
  layout: layout(QUARTER, "U8"),
  fields: "Progressive",
  colour: { Space: { space: "Rec709" } },
  duration: { ticks: 9, timescale: 1 },
};

const clip = () => {
  const uid = (n) => "0".repeat(31) + n;
  const encode = {
    layout: layout(QUARTER, { High: { bits: 10 } }),
    signal: {
      Sdr: { space: "Rec709", intent: "RelativeColorimetric", black_point_compensation: false, gamut: "Clip" },
    },
    dither: "None",
  };
  return callSync("graph", {
    graph: {
      nodes: [
        { uid: uid(1), name: "clip", kind: { FrameSourceRead: { key: "clip" } }, curves: [], inputs: [] },
        { uid: uid(2), name: "out", kind: { EncodeFrame: encode }, curves: [],
          inputs: [{ port: "image", from: uid(1) }] },
      ],
      outputs: [{ name: "frame", from: uid(2) }],
    },
  }).objects.graph;
};

const renderAt = (second) => ({
  outputs: ["frame"],
  keep: [],
  at: { ticks: second, timescale: 1 },
  span: "Instant",
  roi: null,
  scale: { num: 1, den: 1 },
  threads: { Scoped: 2 },
  limits: null,
  placement: "Cpu",
});

const nv12 = (luma) => {
  const memory = new Uint8Array(STRIDE * (H + H / 2)).fill(0xee); // padding, never read
  for (let y = 0; y < H; y++) memory.fill(luma, y * STRIDE, y * STRIDE + W);
  for (let y = H; y < H + H / 2; y++) memory.fill(128, y * STRIDE, y * STRIDE + W);
  return { planes: [memory.subarray(0, H * STRIDE), memory.subarray(H * STRIDE)], strides: [STRIDE, STRIDE] };
};

test("a JavaScript decoder answers a render", async () => {
  const asked = [];
  const frames = frameSource(SPEC, (ticks, timescale) => {
    const second = Math.floor(ticks / timescale);
    asked.push(second);
    if (second > 2) throw new Error(`the decoder has no frame ${second}`);
    const frame = nv12(50 + second);
    // Too short a last plane.
    return second === 2 ? { ...frame, planes: [frame.planes[0], new Uint8Array(W)] } : frame;
  });
  const objects = { graph: clip(), "frame_sources/clip": frames };

  for (const second of [0, 1]) {
    const running = call("render", renderAt(second), objects);
    // Waiting here on an object the render holds could never be answered.
    assert.throws(() => callSync("graph_json", {}, { graph: objects.graph }), { field: "call" });
    const [out] = Object.values((await running).objects);
    const codes = new Uint16Array(data(out).buffer).map((v) => v >> 6);
    assert.equal(codes.length, W * H + (W * H) / 2);
    codes.forEach((code, i) => assert.equal(code, i < W * H ? 4 * (50 + second) : 512, `sample ${i}`));
  }
  await assert.rejects(call("render", renderAt(2), objects), /plane 1 is not a Uint8Array/);
  await assert.rejects(call("render", renderAt(3), objects), /the decoder has no frame 3/);
  assert.deepEqual(asked, [0, 1, 2, 3]);
  assert.throws(() => callSync("render", renderAt(0), objects), { field: "frame_sources" });
});

test("a frame source let go lets go of its decoder", async () => {
  let collected = false;
  const registry = new FinalizationRegistry(() => {
    collected = true;
  });
  (() => {
    const decode = () => nv12(0);
    registry.register(decode, 0);
    frameSource(SPEC, decode);
  })();
  // The object's finaliser, then the function's, then the registry's.
  for (let i = 0; i < 50 && !collected; i++) {
    globalThis.gc();
    await new Promise((done) => setImmediate(done));
  }
  assert.ok(collected);
});

test("the addon wraps every function of the header", () => {
  const addon = readFileSync(new URL("../src/addon.c", import.meta.url), "utf8");
  const missing = Object.entries(FUNCTIONS)
    .filter(([name, platform]) => platform !== "apple" && !new RegExp(`\\b${name}\\b`).test(addon))
    .map(([name]) => name);
  assert.deepEqual(missing, []);
});
