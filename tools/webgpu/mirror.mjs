#!/usr/bin/env node
// The WebGPU half of PIXL's `webgpu-mirror` test instrument (src/gpu/mirror.rs):
// what a GpuSession gives wgpu, given to Dawn, Chrome's WebGPU, frame by frame
// from stdin, strictly in order. PIXL_DAWN names the `webgpu` package's
// directory. The device has what every browser guarantees (no features, no
// limits asked); PIXL_WEBGPU_LIMITS=max asks the adapter's own limits.

import { pathToFileURL } from 'node:url';

const HELLO = 1, MODULE = 2, BUILT = 3, CREATE = 4, DROP = 5, WRITE = 6, CLEAR = 7, BATCH = 8, READ = 9, CARD = 10;
const ANSWERED = new Set([HELLO, BUILT, READ]);

const dir = process.env.PIXL_DAWN;
if (!dir) throw new Error('PIXL_DAWN must name the `webgpu` package directory');
const { create, globals } = await import(pathToFileURL(`${dir}/index.js`).href);
Object.assign(globalThis, globals);
const gpu = create(['backend=vulkan']);
const adapter = await gpu.requestAdapter({ powerPreference: 'high-performance' });
if (!adapter) throw new Error('Dawn found no Vulkan adapter');

const requiredLimits = {};
if (process.env.PIXL_WEBGPU_LIMITS === 'max') {
  for (const name of Object.getOwnPropertyNames(Object.getPrototypeOf(adapter.limits))) {
    const value = adapter.limits[name];
    if (typeof value === 'number') requiredLimits[name] = value;
  }
}
const device = await adapter.requestDevice({ requiredLimits });

// The first thing that went wrong: every answer after it is this error.
let broken = null;
const keep = (message) => {
  console.error(`webgpu mirror: ${message}`);
  broken ??= message;
};
device.addEventListener('uncapturederror', (e) => keep(e.error.message));
device.lost.then((info) => keep(`device lost (${info.reason}): ${info.message}`));

const buffers = new Map();
const pipelines = new Map();
// The card passes' pipelines and their layout (`src/gpu/card.rs`), by the word a batch names them with.
const cards = new Map();
const builds = [];
const unbuilt = [];

const STORAGE = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;

const OPS = {
  [HELLO]() {
    const { maxStorageBufferBindingSize, maxBufferSize, maxComputeWorkgroupsPerDimension, minStorageBufferOffsetAlignment } = device.limits;
    const limits = Buffer.alloc(32);
    [maxStorageBufferBindingSize, maxBufferSize, maxComputeWorkgroupsPerDimension, minStorageBufferOffsetAlignment]
      .forEach((v, i) => limits.writeBigUInt64LE(BigInt(v), i * 8));
    const { vendor, architecture, description } = adapter.info;
    return Buffer.concat([limits, Buffer.from([vendor, architecture, description].filter(Boolean).join(' '))]);
  },

  [MODULE](r) {
    const label = r.str();
    const code = r.str();
    const readOnly = [...r.bytes(r.u32())];
    const entries = Array.from({ length: r.u32() }, () => [r.u32(), r.str()]);
    device.pushErrorScope('validation');
    const module = device.createShaderModule({ label, code });
    const bindings = device.createBindGroupLayout({
      entries: readOnly.map((ro, binding) => ({
        binding,
        visibility: GPUShaderStage.COMPUTE,
        buffer: { type: ro ? 'read-only-storage' : 'storage', hasDynamicOffset: binding === 0 },
      })),
    });
    const layout = device.createPipelineLayout({ bindGroupLayouts: [bindings] });
    const refused = (what) => (e) => unbuilt.push(`${label}${what}: ${e.message}`);
    builds.push(
      device.popErrorScope().then((e) => e && refused('')(e)),
      module.getCompilationInfo().then(({ messages }) => {
        for (const m of messages) {
          if (m.type === 'error') unbuilt.push(`${label}:${m.lineNum}:${m.linePos}: ${m.message}`);
        }
      }),
      ...entries.map(([id, entryPoint]) =>
        device
          .createComputePipelineAsync({ label: entryPoint, layout, compute: { module, entryPoint } })
          .then((pipeline) => pipelines.set(id, { pipeline, bindings }), refused(` ${entryPoint}`)),
      ),
    );
  },

  [CARD](r) {
    const code = r.str();
    const module = device.createShaderModule({ label: 'card', code });
    const bindings = device.createBindGroupLayout({
      entries: [0, 1].map((binding) => ({
        binding,
        visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT,
        buffer: { type: 'read-only-storage', hasDynamicOffset: binding === 0 },
      })),
    });
    const layout = device.createPipelineLayout({ bindGroupLayouts: [bindings] });
    for (const [word, corner, nearest] of [[1, 'corner', 'nearest'], [2, 'corner_as_is', 'nearest_as_is']]) {
      builds.push(
        device
          .createRenderPipelineAsync({
            layout,
            vertex: { module, entryPoint: corner },
            fragment: { module, entryPoint: nearest, targets: [{ format: 'r32uint' }] },
            depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'less' },
          })
          .then((pipeline) => cards.set(word, { pipeline, bindings }), (e) => unbuilt.push(`card: ${e.message}`)),
      );
    }
  },

  async [BUILT]() {
    await Promise.all(builds);
    if (unbuilt.length) throw new Error(`the kernels didn't build:\n${unbuilt.join('\n')}`);
  },

  [CREATE](r) {
    buffers.set(r.u32(), device.createBuffer({ size: r.u64(), usage: STORAGE }));
  },

  [DROP](r) {
    const id = r.u32();
    buffers.get(id).destroy();
    buffers.delete(id);
  },

  [WRITE](r) {
    const buffer = buffers.get(r.u32());
    const at = r.u64();
    device.queue.writeBuffer(buffer, at, r.rest());
  },

  [CLEAR](r) {
    const encoder = device.createCommandEncoder();
    encoder.clearBuffer(buffers.get(r.u32()));
    device.queue.submit([encoder.finish()]);
  },

  [BATCH](r) {
    const words = r.bytes(r.u32());
    const params = device.createBuffer({ size: words.length, usage: STORAGE });
    device.queue.writeBuffer(params, 0, words);
    const encoder = device.createCommandEncoder();
    let open = null;
    const targets = [];
    for (let n = r.u32(); n > 0; n--) {
      const draws = r.u32();
      const { pipeline, bindings } = draws ? cards.get(draws) : pipelines.get(r.u32());
      const binds = Array.from({ length: r.u32() }, () => buffers.get(r.u32()));
      const offset = r.u32();
      const size = r.u32();
      const group = device.createBindGroup({
        layout: bindings,
        entries: [
          { binding: 0, resource: { buffer: params, offset: 0, size } },
          ...binds.map((buffer, i) => ({ binding: i + 1, resource: { buffer } })),
        ],
      });
      if (!draws) {
        open ??= encoder.beginComputePass();
        open.setPipeline(pipeline);
        open.setBindGroup(0, group, [offset]);
        open.dispatchWorkgroups(r.u32(), r.u32(), 1);
        continue;
      }
      open?.end();
      open = null;
      const extent = [r.u32(), r.u32()];
      const vertices = r.u32();
      const into = buffers.get(r.u32());
      const at = r.u64();
      const bytesPerRow = r.u32();
      const attachment = GPUTextureUsage.RENDER_ATTACHMENT;
      const numbers = device.createTexture({ size: extent, format: 'r32uint', usage: attachment | GPUTextureUsage.COPY_SRC });
      const depth = device.createTexture({ size: extent, format: 'depth32float', usage: attachment });
      targets.push(numbers, depth);
      const pass = encoder.beginRenderPass({
        colorAttachments: [{ view: numbers.createView(), loadOp: 'clear', storeOp: 'store' }],
        depthStencilAttachment: { view: depth.createView(), depthClearValue: 1, depthLoadOp: 'clear', depthStoreOp: 'discard' },
      });
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, group, [offset]);
      pass.draw(vertices);
      pass.end();
      encoder.copyTextureToBuffer({ texture: numbers }, { buffer: into, offset: at, bytesPerRow }, extent);
    }
    open?.end();
    device.queue.submit([encoder.finish()]);
    for (const texture of targets) texture.destroy();
    params.destroy();
  },

  async [READ](r) {
    const encoder = device.createCommandEncoder();
    const wants = Array.from({ length: r.u32() }, () => {
      const source = buffers.get(r.u32());
      const at = r.u64();
      const len = r.u64();
      const to = device.createBuffer({ size: Math.max(len, 4), usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
      if (len) encoder.copyBufferToBuffer(source, at, to, 0, len);
      return { to, len };
    });
    device.queue.submit([encoder.finish()]);
    await Promise.all(wants.map(({ to }) => to.mapAsync(GPUMapMode.READ)));
    // `concat` copies, so the mappings may go after it.
    const out = Buffer.concat(wants.map(({ to, len }) => Buffer.from(to.getMappedRange()).subarray(0, len)));
    for (const { to } of wants) to.destroy();
    return out;
  },
};

// A frame's payload being read.
class Reader {
  constructor(payload) {
    this.payload = payload;
    this.at = 0;
  }
  u32() {
    this.at += 4;
    return this.payload.readUInt32LE(this.at - 4);
  }
  u64() {
    this.at += 8;
    return Number(this.payload.readBigUInt64LE(this.at - 8));
  }
  bytes(n) {
    this.at += n;
    return this.payload.subarray(this.at - n, this.at);
  }
  str() {
    return this.bytes(this.u32()).toString();
  }
  rest() {
    return this.bytes(this.payload.length - this.at);
  }
}

// stdin as chunks, each byte copied once into the frame that takes it.
const input = process.stdin[Symbol.asyncIterator]();
const chunks = [];
let held = 0;
async function take(n) {
  while (held < n) {
    const { value, done } = await input.next();
    // The session is gone.
    if (done) process.exit(0);
    chunks.push(value);
    held += value.length;
  }
  held -= n;
  const out = Buffer.allocUnsafe(n);
  for (let at = 0; at < n; ) {
    const chunk = chunks[0];
    const copied = chunk.copy(out, at, 0, n - at);
    at += copied;
    if (copied === chunk.length) chunks.shift();
    else chunks[0] = chunk.subarray(copied);
  }
  return out;
}

const FILTERS = ['validation', 'out-of-memory', 'internal'];
for (;;) {
  const head = await take(8);
  const op = head.readUInt32LE(0);
  const payload = await take(head.readUInt32LE(4));
  for (const filter of FILTERS) device.pushErrorScope(filter);
  let answer;
  try {
    answer = await OPS[op](new Reader(payload));
  } catch (e) {
    keep(e.message);
  }
  for (const error of await Promise.all(FILTERS.map(() => device.popErrorScope()))) {
    if (error) keep(error.message);
  }
  if (ANSWERED.has(op)) {
    const body = broken === null ? (answer ?? Buffer.alloc(0)) : Buffer.from(broken);
    const status = Buffer.alloc(8);
    status.writeUInt32LE(broken === null ? 0 : 1, 0);
    status.writeUInt32LE(body.length, 4);
    process.stdout.write(status);
    process.stdout.write(body);
  }
}
