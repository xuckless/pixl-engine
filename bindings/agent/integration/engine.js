'use strict'
// pixl-agent against the real engine (the Node addon built with enhance, the
// roster's models in tests/models). Run by hand in the dev container, offline:
//
//   node bindings/agent/integration/engine.js <workdir>
//
// The bars, written before the run:
// - **The engine accepts every request pixl-agent writes**: the preview, the
//   segment, faces and upright analyses, the mask measurement, the embedding
//   and `segmentPrompt`, the overlay (raster and polygon masks), and every
//   render a tool makes. Each object ends `pass`, `unconfirmed` or `flag`;
//   no call throws a request error.
// - **Byte parity**: a document compiled for
//   export and rendered as a graph gives the same bytes as `convert` gives
//   the same ConvertRequest built by hand.
// - **Every control template is an identity**: a layer holding only that
//   template, as it is and with each of its controls written at its identity,
//   renders the unedited picture's bytes (16-bit).
// - One end-to-end run per tool family on the test photo: look, find and
//   mask, edit, verify, export. Each answers ok.
// - The figures printed (statuses, checks, confidences) are a record, not
//   bars. Nothing here measures quality.
// - Not exercised: `segmentConcept` (SAM 3's weights are not fetched).

const path = require('node:path')
const fs = require('node:fs')
const root = path.resolve(__dirname, '../../..')
const pixl = require(path.join(root, 'bindings/node'))
const models = require(path.join(root, 'bindings/models'))
const agent = require('..')
const { OPS, catalogue, opEntry, spaceOf, LINEAR, LOOK } = require('../controls')
const { layerNode } = require('../graph')

const workdir = process.argv[2]
if (!workdir) {
  console.error('usage: engine.js <workdir>')
  process.exit(2)
}
fs.mkdirSync(workdir, { recursive: true })

const dir = path.join(root, 'tests/models')
const host = {
  runtime_library: path.join(dir, 'onnxruntime/lib/libonnxruntime.so'),
  provider: 'Cpu',
  session: { threads: 8, optimisation: 'All', deterministic: true, intra_op_spinning: false, cpu_arena: true, dimensions: [] },
}
const ref = (id) => models.ref(id, host, { dir })

const RUN = { placement: 'Cpu', gpu: null, cache: null }
const load = async (model) => (await pixl.model({ model })).objects.model

function convertRequest(file, input, scale, encode) {
  return {
    source: { Path: file },
    sink: 'Bytes',
    input,
    resize: scale === 1 ? 'None' : { Scale: { factor: scale } },
    resampler: 'Lanczos3',
    pixel: { depth: 'Eight', channels: null },
    encode,
    metadata: { exif: false, icc: true, xmp: false, iptc: false },
    color: 'Preserve',
    raw: null,
    upscaler: null,
    grade: null,
    dither: 'None',
    hdr: null,
    sdr: null,
    gain_map: null,
    threads: 8,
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
  }
}

async function adapterFor(file, input, scale, ids, planeLongest) {
  const refs = {}
  const sessions = {}
  for (const id of ids) {
    refs[id] = ref(id)
    // A prompt segmenter's entry is its decoder's session; its encoder's is
    // the host's own, for photoEmbedding (engineAdapter's `sessions`).
    if (refs[id].model) sessions[id] = [await load(refs[id].model)]
    else if (refs[id].decoder) sessions[id] = [await load(refs[id].decoder.model)]
    else sessions[id] = []
  }
  const embeddings = {}
  const frame = convertRequest(file, input, 1, { Png: { compression: 'Fast', filter: 'NoFilter' } })
  if (refs['sam2-1-hiera-tiny']) {
    const { encoder } = refs['sam2-1-hiera-tiny']
    embeddings['sam2-1-hiera-tiny'] = await agent.photoEmbedding(pixl, frame, { encoder, guide: false }, { ...RUN, sessions: [await load(encoder.model)] })
  }
  // Face Mesh's ref is the landmarker; the detector's own ref is YuNet's.
  return agent.engineAdapter(pixl, {
    frame,
    run: { ...RUN, cache: (await pixl.cache({ budget_bytes: 1 << 30 })).objects.cache },
    preview: convertRequest(file, input, scale, { Png: { compression: 'Fast', filter: 'NoFilter' } }),
    planes: { upsample: { Resample: { kernel: 'Bilinear' } }, png: { compression: 'Fast', filter: 'NoFilter' }, bounds_at: 0.5, plane_longest: planeLongest },
    refs,
    sessions,
    embeddings,
    prompt: { candidates: 'HighestPredictedIou', activation: 'Sigmoid' },
    concept: { max_instances: 4, activation: 'Sigmoid' },
    measure: { boundary_tolerance: 2, edge_percentile: 90, edge_tolerance: 3, threads: 8 },
    overlay: { color: { r: 1, g: 0, b: 1 }, opacity: 0.5 },
    upright: { mode: 'Level', focal: 1 },
    workdir,
  })
}

function report(label, o) {
  console.log(`${label}: ${o.label} ${o.status}; ${o.attempts.map((a) => `${a.rung}=${a.result}${a.failed ? `(${a.failed})` : ''}`).join(' ')}`)
  console.log(`  checks: ${o.checks.map((c) => `${c.name}=${c.result}${typeof c.value === 'number' ? ` ${c.value.toFixed(3)}` : ''}`).join(', ')}`)
  if (o.attempts.some((a) => a.error)) console.log(`  errors: ${o.attempts.filter((a) => a.error).map((a) => a.error).join(' | ')}`)
}

/** Byte parity: the hand-built request and the compiled document render the same bytes. */
async function parity(road) {
  const hand = convertRequest(road, 'Jpeg', 0.25, { Jpeg: { quality: 85, subsampling: 'Half', optimize: false, gain_map: null } })
  hand.framing = { orientation: 'Normal', rotate_degrees: 1.5, rotate_resampler: 'Bilinear', crop: { x: 0.1, y: 0.05, width: 0.8, height: 0.9 }, transform: null, outside: 'Crop' }
  hand.grade = {
    layers: [
      {
        name: 'agent', enabled: true, opacity: 1, mask: null, blend: { mode: 'Normal', space: 'LinearWorking' },
        stages: [{ space: 'LinearWorking', ops: [{ Primary: { ...opEntry('Primary', 'linear').template, exposure: 0.3 } }] }],
      },
    ],
  }
  const { source, input, sink, threads, limits, region, inspect, measure, resize, resampler, pixel, encode, metadata, dither, ...look } = hand
  const document = agent.newDocument(look)
  const output = { resize, resampler, pixel, encode, metadata, dither, decode_reduce: null, region: null }
  const compiled = agent.compile(document, { source, input }, output, { threads, limits })
  const a = (await pixl.convert(hand)).objects.file
  const b = (await agent.renderPhoto(pixl, compiled, RUN, { file: true, taps: [] })).image
  const same = Buffer.compare(a, b) === 0
  console.log(`parity: hand ${a.length} bytes, compiled ${b.length} bytes, ${same ? 'identical' : 'DIFFERENT'}`)
  return same ? 0 : 1
}

/** apply_edits drops an op equal to its template, so a template that is not an identity would lose a value. */
async function identities(road) {
  const convert = { ...convertRequest(road, 'Jpeg', 0.25, { Png: { compression: 'Fast', filter: 'NoFilter' } }), pixel: { depth: 'Sixteen', channels: null } }
  const render = async (layers) => (await agent.renderPhoto(pixl, { convert, layers }, RUN, { file: true, taps: [] })).image
  const plain = await render([])
  let failures = 0
  for (const { op, stage, template } of OPS) {
    if (template === null) continue
    const written = JSON.parse(JSON.stringify(template))
    for (const c of catalogue().filter((c) => c.op === op && c.stage === stage && c.identity !== null)) {
      const [field, sub] = c.path
      if (sub) written[field][sub] = c.identity
      else written[field] = c.identity
    }
    for (const [how, value] of [['template', template], ['identities', written]]) {
      const layer = { name: 'agent', enabled: true, opacity: 1, mask: null, blend: { mode: 'Normal', space: LINEAR }, stages: [{ space: spaceOf(stage), ops: [{ [op]: value }] }] }
      if (Buffer.compare(plain, await render([layerNode(layer)])) !== 0) {
        failures++
        console.log(`FAIL ${op} (${stage}) ${how}: not the unedited picture`)
      }
    }
  }
  return failures
}

/** One run per tool family through the real binding. */
async function families(road, engine, ids) {
  const info = (await pixl.probe({ source: { Path: road } })).report
  const ctx = {
    pixl,
    engine,
    models: {
      has: (id) => ids.includes(id),
      entry: (id) => models.manifest().find((m) => m.id === id),
      ref: (id, values) => models.ref(id, { ...host, ...values }, { dir }),
    },
    photo: { source: { Path: road }, input: 'Jpeg', info },
    document: agent.newDocument({ color: 'Preserve' }),
    workdir,
    consent: { full_resolution: true },
    settings: {
      host: { threads: 8, limits: null, placement: 'Cpu' },
      preview: { longest: 1024, resampler: 'Lanczos3', pixel: { depth: 'Eight', channels: null }, encode: { Jpeg: { quality: 85, subsampling: 'Half', optimize: false, gain_map: null } }, metadata: { exif: false, icc: true, xmp: false, iptc: false }, dither: 'None' },
      crop: { pixel: { depth: 'Eight', channels: null }, encode: { Png: { compression: 'Fast', filter: 'NoFilter' } }, metadata: { exif: false, icc: true, xmp: false, iptc: false }, dither: 'None' },
      framing: { orientation: 'Normal', rotate_resampler: 'Bilinear', outside: 'Crop' },
      retouch: { space: LOOK, remove_context: 1 },
      lens: null,
      scopes: { waveform: null, vectorscope: null, chromaticity: null },
      analyze: { at: 'Working', domain: 'Linear', bins: 256, percentiles: [0.01, 0.5, 0.99], clip_low: 0, clip_high: 1, hue_bins: 36, stride: 1, transparent: 'Exclude', noise: false, scopes: null },
      export: { formats: { JPEG: { Jpeg: { quality: 85, subsampling: 'Half', optimize: false, gain_map: null } } }, resampler: 'Lanczos3', pixel: { depth: 'Eight', channels: null }, metadata: { exif: true, icc: true, xmp: true, iptc: true }, dither: 'None' },
    },
  }
  let failures = 0
  const step = async (name, input) => {
    const a = await agent.run(name, input, ctx)
    console.log(`${name}: ${a.ok ? a.summary : `REFUSED ${a.error.code} ${a.error.field}: ${a.error.message}`}`)
    if (!a.ok) failures++
    else if (a.document) ctx.document = a.document
    return a
  }
  await step('describe_photo', {})
  await step('preview', {})
  await step('view_crop', { rect: [0.4, 0.4, 0.2, 0.2] })
  await step('find', { name: 'sky', by: 'region', region: 'sky' })
  await step('refine_mask', { mask: 'sky', feather: 0.01 })
  await step('apply_edits', { changes: [{ set: 'tone.highlights', value: -0.3 }, { set: 'exposure', value: -0.4, on: 'sky' }, { set: 'vibrance.amount', value: 0.2 }] })
  await step('geometry', { ratio: [3, 2] })
  await step('measure_mask', { mask: 'sky' })
  await step('compare', {})
  await step('export_proposal', { format: 'JPEG', longest: 1200 })
  return failures
}

async function main() {
  const road = path.join(root, 'tests/images/jpeg_test.jpeg')
  const face = path.join(root, 'tests/images/faces/cristoforetti.png')
  let failures = 0
  failures += await parity(road)
  failures += await identities(road)
  // The human path: the named planes, the subject, a typed phrase.
  const ids = ['dinov2-s-ade', 'u2netp', 'depth-anything-v2-small', 'sam2-1-hiera-tiny']
  const roadEngine = await adapterFor(road, 'Jpeg', 0.128, ids, 768)
  const t0 = Date.now()
  const { proposal, dropped } = await agent.auto({ engine: roadEngine, phrases: ['gravel road'], find_timeout_ms: null })
  for (const o of proposal.scene.objects) report('auto', o)
  console.log(`dropped: ${dropped.map((d) => `${d.label} (${d.reason})`).join(', ') || 'none'}`)
  console.log(`road: ${Date.now() - t0} ms (a record, not a figure)`)

  const faceEngine = await adapterFor(face, 'Png', 1, ['yunet-2023mar', 'face-mesh-v2', 'u2netp'], null)
  const eyes = await agent.select({ engine: faceEngine, target: { label: 'eyes', finder: 'face_part', prompt: 'eyes', box: null, intent: 'the eyes', subject: false }, find_timeout_ms: null })
  report('select', eyes)
  if (!eyes.mask || eyes.mask.kind !== 'polygons' || eyes.mask.polygons.length !== 2) {
    failures++
    console.log('FAIL the eyes are not two polygons')
  }
  const subject = await agent.select({ engine: faceEngine, target: { label: 'person', finder: 'subject', prompt: null, box: null, intent: 'the person', subject: true }, find_timeout_ms: null })
  report('select', subject)
  const cup = await agent.select({ engine: roadEngine, target: { label: 'road', finder: 'point', prompt: null, box: null, points: [[0.5, 0.85]], intent: '', subject: false }, find_timeout_ms: null })
  report('select', cup)

  for (const o of [...proposal.scene.objects, eyes, subject, cup]) {
    for (const a of o.attempts) if (a.failed === 'engine' && !/no ref for/.test(a.error || '')) {
      failures++
      console.log(`FAIL an engine request was refused: ${o.label} ${a.rung}: ${a.error}`)
    }
  }
  // The agent path.
  failures += await families(road, roadEngine, ids)
  console.log(failures ? `FAIL ${failures}` : 'PASS: parity held, the engine accepted every request pixl-agent wrote, every family answered')
  process.exit(failures ? 1 : 0)
}

main().catch((e) => {
  console.log(`FAIL ${e.stack || e}`)
  process.exit(1)
})
