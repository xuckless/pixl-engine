// The model calls through the addon, on a real ONNX Runtime: the one bundled
// beside the .node when this is a release build (release.yml runs this file
// after bundling), else the one tests/models/fetch.sh downloads for the engine
// tests (`sh tests/models/fetch.sh --runtime`). Neither is a failure, never a
// skip. The models are the committed synthetic ones.
import { test } from 'node:test'
import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import { existsSync, readFileSync } from 'node:fs'
import { join } from 'node:path'
import { cancelledAt, decodeOf, engine, image, measuredBy, node, refused, repo, uid } from './support.mjs'

const synthetic = (name) => join(repo, 'tests/models/synthetic', `${name}.onnx`)

function runtime() {
  try {
    const r = engine.bundledRuntime()
    return { library: r.library, providers: r.providers, bundled: true }
  } catch (err) {
    if (err.code !== 'RuntimeNotBundled') throw err
  }
  const dir = join(repo, 'tests/models/onnxruntime/lib')
  for (const name of ['libonnxruntime.dylib', 'libonnxruntime.so', 'onnxruntime.dll']) {
    if (existsSync(join(dir, name))) return { library: join(dir, name), providers: ['cpu'], bundled: false }
  }
  assert.fail(`no ONNX Runtime bundled beside the addon and none under ${dir}: run sh tests/models/fetch.sh --runtime`)
}

const rt = runtime()
const session = { threads: 2, optimisation: 'All', deterministic: true, intra_op_spinning: false, cpu_arena: true, dimensions: [] }
const unit = (name) => ({
  name,
  layout: 'Nchw',
  order: 'Rgb',
  element: 'F32',
  mean: { r: 0, g: 0, b: 0 },
  std: { r: 1, g: 1, b: 1 },
})

test('the addon carries enhance, and a bundled runtime says what it is', () => {
  assert.ok(engine.hasEnhance())
  if (rt.bundled) {
    const r = engine.bundledRuntime()
    assert.ok(existsSync(r.library), r.library)
    assert.match(r.version, /^1\.\d+\.\d+$/)
    assert.equal(engine.runtimeLibraryPath(), r.library)
  }
})

test('benchmark runs a synthetic model on every provider the runtime carries', async () => {
  const provider = {
    cpu: 'Cpu',
    coreml: { CoreMl: { units: 'All', format: 'MlProgram', static_shapes: false, low_precision_gpu: false } },
    directml: { DirectMl: { device: 0 } },
  }
  const { report } = await engine.benchmark({
    cases: rt.providers.map((p) => ({
      name: p,
      model: { Onnx: { model_path: synthetic('identity1_nchw_f32'), runtime_library: rt.library, provider: provider[p], session } },
      feed: { Image: { input: unit('input'), width: 64, height: 64, conditioning: [] } },
    })),
    repeats: 3,
    budgets: { max_load_ms: 60000, max_run_ms: 60000, max_memory_mb: 16384 },
  })
  console.log(`ONNX Runtime ${report.runtime_version}`)
  for (const c of report.cases) console.log(`  ${c.name}: registered ${c.registered}, ${c.error ?? `median ${c.median_run_ms} ms`}`)
  assert.match(report.runtime_version, /^1\./)
  const cpu = report.cases.find((c) => c.name === 'cpu')
  assert.ok(cpu.registered && cpu.fits, JSON.stringify(cpu))
  assert.deepEqual(cpu.output_shapes, [[1, 3, 64, 64]])
  const coreml = report.cases.find((c) => c.name === 'coreml')
  if (coreml && process.arch === 'arm64') assert.ok(coreml.registered && coreml.fits, JSON.stringify(coreml))
  // A runtime without the DirectML provider compiled in is a packaging fault;
  // a machine without a DirectX 12 device is not.
  const dml = report.cases.find((c) => c.name === 'directml')
  if (dml) assert.ok(!/built without the DirectML provider/.test(dml.error ?? ''), JSON.stringify(dml))
})

/** The identity model with some of its fields changed. */
const onnx = (change) => ({
  Onnx: { model_path: synthetic('identity1_nchw_f32'), runtime_library: rt.library, provider: 'Cpu', session, ...change },
})
const identity = onnx({})

/** One coverage plane read off the identity model's output, a channel each. */
const channel = (index, name) => ({ indices: [index], name })
const letterbox = { Letterbox: { fill: { r: 0, g: 0, b: 0 }, anchor: 'Centre' } }

/** `segment` of test222.png (2698 × 1176) on the identity model. */
const segment = ({ planes = [channel(0, 'red')], outputs, fit = 'Stretch', upsample = { Resample: { kernel: 'Bilinear' } }, plane_longest = null } = {}) => ({
  Segment: {
    region: null,
    segmenter: {
      Classes: {
        model: identity,
        model_space: 'Srgb',
        input: unit('input'),
        scale: 'Unit',
        size: { Fixed: { width: 64, height: 64 } },
        fit,
        resampler: 'Bilinear',
        outputs: outputs ?? [{ tensor: 'output', layout: 'Nchw', activation: 'None', quantity: 'Coverage', planes }],
      },
    },
    upsample,
    refine: null,
    bounds_at: 0.5,
    png: { compression: 'Fast', filter: 'NoFilter' },
    plane_longest,
  },
})

const photo = node(1, await decodeOf(image('test222.png'), 'Png'))
const analysed = (analysis, objects, options) =>
  measuredBy([photo, node(2, { ImageAnalysis: { analysis } }, { image: 1 })], 2, objects, options)
const of = (field) => refused(`nodes[${uid(2)}].${field}`)
const planePng = (found, i) => found.objects[`outputs/found/planes/${i}/png`]
const sizeOf = (png) => [png.readUInt32BE(16), png.readUInt32BE(20)]

test('a segmentation gives each plane as a PNG the size of the frame', async () => {
  const found = await analysed(segment({
    planes: [channel(0, 'red'), channel(2, 'blue')],
    fit: letterbox,
    upsample: { Guided: { radius: 0.05, epsilon: 0.001 } },
  }))
  assert.deepEqual([found.report.frame_width, found.report.frame_height], [2698, 1176])
  assert.deepEqual(found.report.planes.map((p) => p.name), ['red', 'blue'])
  found.report.planes.forEach((p, i) => {
    const png = planePng(found, i)
    assert.equal(png.subarray(1, 4).toString(), 'PNG')
    assert.deepEqual(sizeOf(png), [2698, 1176])
    // 16 bits, one grey channel.
    assert.deepEqual([png[24], png[25]], [16, 0])
    assert.ok(p.coverage > 0 && p.coverage < 1, `${p.name}: ${p.coverage}`)
  })
  await assert.rejects(analysed(segment({ outputs: [] })), of('segmenter.outputs'))
})

test('a loaded model serves the calls that name it, and a closed one is refused', async () => {
  const load = async (model) => (await engine.model({ model })).objects.model
  const model = await load(identity)
  const fresh = await analysed(segment())
  const held = await analysed(segment(), { 'models/identity': model })
  assert.deepEqual(planePng(held, 0), planePng(fresh, 0))
  assert.equal(fresh.report.session_wait_ms, null)
  assert.equal(held.report.model_load_ms, 0)
  assert.equal(typeof held.report.session_wait_ms, 'number')

  const other = await load(onnx({ model_path: synthetic('invert1_nchw_f32') }))
  // A graph's sessions are every node's: one this node has no use for is left alone.
  assert.equal((await analysed(segment(), { 'models/other': other })).report.session_wait_ms, null)
  await assert.rejects(analysed(segment(), { 'models/identity': {} }), TypeError)
  model.close()
  assert.equal(model.closed, true)
  await assert.rejects(analysed(segment(), { 'models/identity': model }), (e) => e.code === 'InvalidRequest')
})

test('a session states whether it spins (Pass 114)', async () => {
  const model = onnx({ session: { ...session, intra_op_spinning: true } })
  assert.equal(typeof (await engine.model({ model })).report.load_ms, 'number')
  const { intra_op_spinning: _, ...without } = session
  await assert.rejects(engine.model({ model: onnx({ session: without }) }), (e) => {
    assert.match(e.message, /intra_op_spinning/)
    return refused('request')(e)
  })
})

const encoderPath = synthetic('sam_encoder_pool')
const encoderSha = createHash('sha256').update(readFileSync(encoderPath)).digest('hex')

/** A prompt embedding of test222.png on the synthetic encoder. */
const embed = (options) => analysed({
  PromptEmbedding: {
    encoder: {
      model: onnx({ model_path: encoderPath }),
      model_space: 'Srgb',
      input: unit('image'),
      scale: 'Unit',
      size: { Fixed: { width: 64, height: 64 } },
      fit: 'Stretch',
      resampler: 'Bilinear',
      embedding: ['high_res_feats_0', 'high_res_feats_1', 'image_embed'],
    },
    guide: true,
  },
}, {}, options)

const prompt = {
  decoder: {
    model: onnx({ model_path: synthetic('sam_decoder_box') }),
    encoder: { File: { sha256: encoderSha } },
    point_coords: 'point_coords',
    point_labels: 'point_labels',
    mask_input: 'mask_input',
    has_mask_input: 'has_mask_input',
    masks: 'masks',
    iou_predictions: 'iou_predictions',
  },
  prompt: { rect: { x: 0.25, y: 0.25, width: 0.25, height: 0.5 }, points: [] },
  candidates: 'All',
  activation: 'None',
  upsample: { Guided: { radius: 0.1, epsilon: 0.001 } },
  bounds_at: 0.5,
  png: { compression: 'Fast', filter: 'NoFilter' },
  threads: 2,
  plane_longest: null,
}

test('a prompt embedding is an object the decode takes back, and its logits come back as a Float32Array', async () => {
  const made = await embed()
  assert.deepEqual(made.report.provenance.encoder, { File: { sha256: encoderSha } })
  assert.equal(made.report.provenance.frame_width, 2698)
  assert.equal(typeof made.report.report.model_ms, 'number')
  const embedding = made.objects[made.report.embedding]
  const { bytes } = (await engine.embeddingBytes({}, { embedding })).objects
  assert.equal(bytes.subarray(0, 7).toString(), 'PIXLEMB')
  const back = await engine.embedding({}, { bytes })
  assert.deepEqual(back.report.provenance, made.report.provenance)
  assert.equal(back.report.report, null)
  await assert.rejects(engine.embedding({}, { bytes: Buffer.from('nope') }), (e) => e.code === 'InvalidRequest')

  const first = await engine.segmentPrompt(prompt, { embedding: back.objects.embedding })
  assert.deepEqual(first.report.planes.map((p) => p.candidate), [0, 1, 2])
  for (const i of [0, 1, 2]) {
    assert.equal(sizeOf(first.objects[`planes/${i}/png`])[0], 2698)
    const logits = first.objects[`planes/${i}/logits`]
    assert.ok(logits instanceof Float32Array && logits.length === 256, `${logits}`)
  }
  const mask_input = first.objects['planes/0/logits']
  const again = await engine.segmentPrompt({ ...prompt, candidates: 'HighestPredictedIou' }, { embedding, mask_input })
  assert.equal(again.report.mask_input, true)
  assert.equal(again.report.planes[0].candidate, 1)
  assert.deepEqual(again.objects['planes/0/logits'], mask_input)
  await assert.rejects(engine.segmentPrompt(prompt), refused('embedding'))
  await assert.rejects(engine.segmentPrompt(prompt, { embedding: {} }), TypeError)
  embedding.close()
  await assert.rejects(engine.segmentPrompt(prompt, { embedding }), (e) => e.code === 'InvalidRequest')
  await assert.rejects(engine.embeddingBytes({}, {}), refused('embedding'))
})

test('plane_longest brings planes back at a preview size, with bounds in frame pixels', async () => {
  // 2698 × 1176 at a longer side of 512: 512 × 223 (223.17).
  const full = (await analysed(segment())).report
  const preview = await analysed(segment({ plane_longest: 512 }))
  assert.deepEqual([full.plane_width, full.plane_height], [2698, 1176])
  assert.deepEqual([preview.report.plane_width, preview.report.plane_height], [512, 223])
  assert.deepEqual([preview.report.frame_width, preview.report.frame_height], [2698, 1176])
  assert.deepEqual(sizeOf(planePng(preview, 0)), [512, 223])
  const b = preview.report.planes[0].bounds
  assert.ok(b && b.x + b.width <= 2698 && b.y + b.height <= 1176, JSON.stringify(b))
  await assert.rejects(analysed(segment({ plane_longest: 2699 })), of('plane_longest'))

  const { report, objects } = await embed()
  const embedding = objects[report.embedding]
  const one = { ...prompt, candidates: { Index: 0 } }
  const live = await engine.segmentPrompt({ ...one, plane_longest: 512 }, { embedding })
  assert.deepEqual([live.report.plane_width, live.report.plane_height], [512, 223])
  assert.equal(sizeOf(live.objects['planes/0/png'])[0], 512)
  const whole = await engine.segmentPrompt(one, { embedding })
  assert.deepEqual(live.objects['planes/0/logits'], whole.objects['planes/0/logits'])
})

test('a signal cancels the model calls, and one that never aborts changes nothing', async () => {
  const signal = AbortSignal.abort()
  await assert.rejects(analysed(segment(), {}, { signal }), cancelledAt(/^nodes\[/))
  await assert.rejects(embed({ signal }), cancelledAt(/^nodes\[/))
  const { report, objects } = await embed()
  const embedding = objects[report.embedding]
  await assert.rejects(engine.segmentPrompt(prompt, { embedding }, { signal }), cancelledAt(/^model$/))
  await assert.rejects(
    engine.benchmark({
      cases: [{
        name: 'identity',
        model: identity,
        feed: { Image: { input: unit('input'), width: 32, height: 32, conditioning: [] } },
      }],
      repeats: 2,
      budgets: { max_load_ms: 60000, max_run_ms: 60000, max_memory_mb: 16384 },
    }, {}, { signal }),
    cancelledAt(/^benchmark$/),
  )
  await assert.rejects(engine.model({ model: identity }, {}, { signal }), cancelledAt(/^load$/), 'before anything loads (OBS-5)')

  const quiet = { signal: new AbortController().signal }
  assert.deepEqual(planePng(await analysed(segment(), {}, quiet), 0), planePng(await analysed(segment()), 0))
  const decode = async (options) => (await engine.segmentPrompt(prompt, { embedding }, options)).objects['planes/0/png']
  assert.deepEqual(await decode(quiet), await decode())
  await assert.rejects(decode({ signal: {} }), TypeError)
})

test('benchmark refuses an empty list of cases by its field', async () => {
  await assert.rejects(
    engine.benchmark({ cases: [], repeats: 1, budgets: { max_load_ms: 1, max_run_ms: 1, max_memory_mb: 1 } }),
    refused('cases'),
  )
})
