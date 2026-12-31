'use strict'
// Every tool on the fake engine and a fake binding: its success and its
// refusal, the one answer shape, and that every request a tool sends and
// every document it answers is one the engine's schema takes.
const test = require('node:test')
const assert = require('node:assert/strict')
const fs = require('node:fs')
const { run, TOOLS, toolList, checkDocument } = require('..')
const { fakeEngine } = require('./fake')
const { toolCtx, fakePixl, pixlError, fakeModels, stats, SETTINGS } = require('./agent-fake')
const { check } = require('../schema-check')
const { opEntry } = require('../controls')
const { newDocument } = require('../document')
const { layerOf } = require('../graph')
const { maskJson } = require('../engine')
const schema = require('../manifest/engine.schema.json')

const tilt = { vertical: 0, horizontal: 0, rotate: 1.2, focal: 1.1, aspect: 0, scale: 1, offset: { x: 0, y: 0 } }
const ANSWER = ['ok', 'summary', 'data', 'document', 'project', 'changed', 'preview', 'files', 'next', 'warnings']

/** A success, in the one shape, its document valid when it has one. */
function success(a) {
  assert.equal(a.ok, true, JSON.stringify(a.error))
  assert.deepEqual(Object.keys(a), ANSWER)
  assert.ok(a.summary.length > 0)
  if (a.document) assert.deepEqual(checkDocument(a.document), [])
  return a
}

/** A refusal, in the one shape, naming `field`. */
function refusal(a, code, field) {
  assert.equal(a.ok, false, a.summary)
  assert.deepEqual(Object.keys(a), ['ok', 'error', 'next'])
  assert.deepEqual(Object.keys(a.error), ['code', 'field', 'message', 'valid'])
  assert.equal(a.error.code, code, a.error.message)
  assert.equal(a.error.field, field, a.error.message)
  return a
}

/** Every request the fake binding saw, against the engine's schema. */
function requestsValid(pixl) {
  assert.ok(pixl.renders.length > 0)
  const holds = (def, value) => assert.deepEqual(check({ $ref: `#/$defs/${def}` }, value, schema), [], `${def}: ${JSON.stringify(value).slice(0, 200)}`)
  for (const { convert, measures } of pixl.renders) {
    holds('ConvertRequest', convert)
    for (const m of measures) holds('Measure', m)
  }
}

const planes = { finds: { sky: {}, vegetation: {}, subject: {}, text: {}, box: {}, point: {} }, subject: { png: Buffer.from('s'), threshold: 0.5 }, compare: { iou: 0.9 }, tilt }

/** A context holding one found mask, "sky". */
async function withSky(over = {}) {
  const ctx = toolCtx({ engine: fakeEngine(planes), ...over })
  const a = success(await run('find', { name: 'sky', by: 'region', region: 'sky' }, ctx))
  return { ...ctx, document: a.document }
}

test('the tools: one list, unique names, every input schema a schema-check object', () => {
  assert.equal(TOOLS.length, 26)
  assert.equal(new Set(TOOLS.map((t) => t.name)).size, 26)
  for (const t of [...toolList('photo'), ...toolList('project')]) {
    assert.deepEqual(Object.keys(t), ['name', 'title', 'description', 'input_schema'])
    assert.equal(t.input_schema.type, 'object', t.name)
    assert.equal(t.input_schema.additionalProperties, false, t.name)
    assert.ok(t.description.length <= 600, `${t.name}: ${t.description.length} characters`)
  }
})

test('the description budget: each tool list is under 8,000 tokens (characters / 4)', () => {
  const tokens = Math.max(...['photo', 'project'].map((set) => JSON.stringify(toolList(set)).length / 4))
  assert.ok(tokens < 8000, `${tokens} tokens`)
})

test('run refuses an unknown tool, a bad input by field, and rethrows a host bug', async () => {
  refusal(await run('nope', {}, toolCtx()), 'UnknownTool', 'name')
  const extra = refusal(await run('preview', { size: 3 }, toolCtx()), 'InvalidInput', 'size')
  assert.match(extra.error.message, /unknown field size/)
  const missing = refusal(await run('find', { by: 'box' }, toolCtx()), 'InvalidInput', 'name')
  assert.match(missing.error.message, /missing name/)
  const range = refusal(await run('enhance', { level: 1, strength: 2 }, toolCtx()), 'InvalidInput', 'strength')
  assert.deepEqual(range.error.valid, [0, 1])
  await assert.rejects(run('preview', {}, { ...toolCtx(), settings: undefined }), /preview: ctx.settings.preview is required/)
})

test('describe_photo: the photo, its light, the regions it holds and the document', async () => {
  const ctx = toolCtx({ engine: fakeEngine(planes) })
  const a = success(await run('describe_photo', {}, ctx))
  assert.deepEqual([a.data.photo.width, a.data.photo.height, a.data.photo.hdr], [4000, 3000, false])
  assert.equal(a.data.light.luma_mean, 0.4)
  assert.deepEqual(a.data.regions.map((r) => r.label), ['sky', 'vegetation', 'subject'])
  assert.ok(a.data.unavailable.some((u) => u.label === 'water'))
  assert.equal(a.document, null, 'describing changes nothing')
  assert.deepEqual(ctx.pixl.renders[0].request.outputs, ['light'], 'no file is made to measure one')
  requestsValid(ctx.pixl)
  // The engine's refusal keeps its field.
  const pixl = fakePixl({ convertError: pixlError('InvalidRequest', 'raw', 'a RAW needs raw') })
  refusal(await run('describe_photo', {}, toolCtx({ pixl })), 'InvalidRequest', 'raw')
})

test('preview: the document at the preview size; the engine refuses by field', async () => {
  const ctx = toolCtx()
  const a = success(await run('preview', {}, ctx))
  assert.deepEqual([a.data.width, a.data.height], [1024, 768])
  assert.equal(a.preview.mime, 'image/png')
  const request = ctx.pixl.renders[0].convert
  assert.deepEqual([request.sink, request.resize, request.inspect, request.region], ['Bytes', { Scale: { factor: 0.256 } }, null, null])
  requestsValid(ctx.pixl)
  refusal(await run('preview', {}, toolCtx({ pixl: fakePixl({ convertError: pixlError('Grade', 'grade.layers[0].stages[0].ops[0]', 'bad op') }) })), 'Grade', 'grade.layers[0].stages[0].ops[0]')
})

test('view_crop: refused without the user\'s consent; with it, the region at full resolution', async () => {
  refusal(await run('view_crop', { rect: [0.1, 0.1, 0.2, 0.2] }, toolCtx()), 'NoConsent', 'consent.full_resolution')
  const ctx = toolCtx({ consent: { full_resolution: true } })
  const a = success(await run('view_crop', { rect: [0.25, 0.5, 0.25, 0.25] }, ctx))
  assert.deepEqual(a.data.region, { x: 1000, y: 1500, width: 1000, height: 750, margin: 0 })
  assert.deepEqual(ctx.pixl.renders[0].convert.resize, 'None')
  assert.deepEqual(ctx.pixl.renders[0].request.roi, { x: 1000, y: 1500, width: 1000, height: 750 })
  requestsValid(ctx.pixl)
  refusal(await run('view_crop', { rect: [0.9, 0.1, 0.2, 0.2] }, ctx), 'InvalidInput', 'rect')
})

test('scopes: the light as numbers, with the scopes the host asks for', async () => {
  const ctx = toolCtx({ settings: { ...SETTINGS, scopes: { waveform: null, vectorscope: null, chromaticity: null } } })
  const a = success(await run('scopes', {}, ctx))
  assert.equal(a.data.luma_histogram.length, 32)
  assert.ok(Math.abs(a.data.luma_histogram.reduce((x, y) => x + y, 0) - 1) < 0.01)
  assert.equal(a.data.hue_histogram.length, 12)
  assert.deepEqual(fs.readdirSync(ctx.workdir), [], 'the picture is measured where it is made')
  const [{ measures, edits }] = ctx.pixl.renders
  assert.equal(measures.length, 1)
  assert.equal(edits.find((e) => e.AddNode).AddNode.node.inputs[0].from, 's', 'what the file is written from')
  const pixl = fakePixl({ convertError: pixlError('Color', null, 'no profile') })
  refusal(await run('scopes', {}, { ...ctx, pixl }), 'Color', null)
})

test('list_finders: what the host gave', async () => {
  const a = success(await run('list_finders', {}, toolCtx({ models: fakeModels(['u2netp']) })))
  assert.deepEqual(a.data.filter((f) => f.available).map((f) => f.by), ['subject'])
  refusal(await run('list_finders', { all: true }, toolCtx()), 'InvalidInput', 'all')
})

test('find: a mask stored by name, checked, with its overlay; refusals name the input', async () => {
  const ctx = toolCtx({ engine: fakeEngine(planes) })
  const a = success(await run('find', { name: 'sky', by: 'region', region: 'sky' }, ctx))
  assert.equal(a.data.status, 'pass')
  assert.deepEqual(a.changed, ['/masks/sky'])
  const record = a.document.masks.sky
  assert.ok(fs.existsSync(record.file))
  assert.deepEqual(record.mask.components[0].shape, { Raster: { source: { Png: record.file }, resampler: 'Bilinear' } })
  assert.equal(a.preview.mime, 'image/png')
  assert.equal(ctx.document.masks.sky, undefined, 'the document given is never changed')
  // Each way of finding.
  success(await run('find', { name: 'dog', by: 'box', box: [0.1, 0.1, 0.3, 0.3] }, ctx))
  success(await run('find', { name: 'cup', by: 'point', points: [[0.4, 0.5]] }, ctx))
  success(await run('find', { name: 'me', by: 'subject' }, ctx))
  success(await run('find', { name: 'car', by: 'phrase', phrase: 'the red car' }, ctx))
  refusal(await run('find', { name: 'x', by: 'phrase' }, ctx), 'InvalidInput', 'phrase')
  refusal(await run('find', { name: 'x', by: 'phrase', phrase: 'exposure' }, ctx), 'InvalidInput', 'phrase')
  refusal(await run('find', { name: 'x', by: 'region', region: 'moon' }, ctx), 'InvalidInput', 'region')
  const missing = new Error('no ref for sam2-1-hiera-tiny'); missing.code = 'MissingModel'
  const none = toolCtx({ engine: fakeEngine({ finds: { box: missing } }) })
  refusal(await run('find', { name: 'x', by: 'box', box: [0.1, 0.1, 0.2, 0.2] }, none), 'MissingModel', 'by')
  refusal(await run('find', { name: 'x', by: 'region', region: 'water' }, toolCtx({ engine: fakeEngine() })), 'NotFound', 'by')
})

test('combine: a union or a subtraction of named masks; refined parts and unknown names refused', async () => {
  let ctx = await withSky()
  ctx = { ...ctx, document: success(await run('find', { name: 'trees', by: 'region', region: 'vegetation' }, ctx)).document }
  const a = success(await run('combine', { name: 'outdoors', parts: [{ mask: 'sky', mode: 'add' }, { mask: 'trees', mode: 'add' }] }, ctx))
  assert.deepEqual(a.document.masks.outdoors.mask.components.map((c) => c.mode), ['Add', 'Add'])
  const b = success(await run('combine', { name: 'sky only', parts: [{ mask: 'outdoors', mode: 'add' }, { mask: 'trees', mode: 'subtract' }] }, { ...ctx, document: a.document }))
  assert.deepEqual(b.document.masks['sky only'].mask.components.map((c) => c.mode), ['Add', 'Add', 'Subtract'])
  refusal(await run('combine', { name: 'x', parts: [{ mask: 'sky', mode: 'add' }, { mask: 'moon', mode: 'add' }] }, ctx), 'UnknownMask', 'parts/1/mask')
  refusal(await run('combine', { name: 'x', parts: [{ mask: 'sky', mode: 'subtract' }, { mask: 'trees', mode: 'add' }] }, ctx), 'InvalidInput', 'parts/0/mode')
  refusal(await run('combine', { name: 'x', parts: [{ mask: 'sky', mode: 'add' }, { mask: 'outdoors', mode: 'intersect' }] }, { ...ctx, document: a.document }), 'InvalidInput', 'parts/1/mask')
  const inverted = success(await run('refine_mask', { mask: 'sky', invert: true }, ctx))
  refusal(await run('combine', { name: 'x', parts: [{ mask: 'sky', mode: 'add' }, { mask: 'trees', mode: 'add' }] }, { ...ctx, document: inverted.document }), 'InvalidInput', 'parts/0/mask')
})

test('refine_mask: the edge changes and the layers using the mask follow it', async () => {
  const ctx = await withSky()
  const edited = success(await run('apply_edits', { changes: [{ set: 'exposure', value: -0.5, on: 'sky' }] }, ctx))
  const a = success(await run('refine_mask', { mask: 'sky', feather: 0.02, shift: 0.01, grow: 0.03 }, { ...ctx, document: edited.document }))
  const mask = a.document.masks.sky.mask
  assert.deepEqual([mask.edge.feather.radius, mask.edge.shift, mask.edge.grow, mask.space], [0.02, 0.01, 0.03, null])
  const [sky] = a.document.layers
  assert.deepEqual(layerOf(sky).mask, mask)
  assert.equal(sky.uid, edited.document.layers[0].uid)
  assert.ok(a.changed.some((c) => c.startsWith(`nodes[${sky.uid}]/layer/mask`)))
  refusal(await run('refine_mask', { mask: 'sky' }, ctx), 'InvalidInput', 'mask')
  refusal(await run('refine_mask', { mask: 'moon', feather: 0.1 }, ctx), 'UnknownMask', 'mask')
  refusal(await run('refine_mask', { mask: 'sky', refine: { Snap: 1 } }, ctx), 'InvalidInput', 'refine')
})

test('list_controls: groups, a group, a search; a bad group refused with the valid set', async () => {
  const groups = success(await run('list_controls', {}, toolCtx()))
  assert.ok(groups.data.length >= 8)
  const light = success(await run('list_controls', { group: 'light' }, toolCtx()))
  const highlights = light.data.find((c) => c.id === 'tone.highlights')
  assert.deepEqual([highlights.identity, highlights.typical], [0, [-1, 1]])
  const warm = success(await run('list_controls', { search: 'highlights' }, toolCtx()))
  assert.ok(warm.data.length > 0 && warm.data.every((c) => `${c.id} ${c.description}`.toLowerCase().includes('highlights')))
  const bad = refusal(await run('list_controls', { group: 'sound' }, toolCtx()), 'InvalidInput', 'group')
  assert.ok(bad.error.valid.includes('light'))
})

test('apply_edits: set, reset, a whole op, opacity, removal; all or nothing; the host\'s layers kept', async () => {
  const host = { name: 'Basic', enabled: true, opacity: 1, mask: null, blend: { mode: 'Normal', space: 'LinearWorking' }, stages: [{ space: 'LinearWorking', ops: [{ Primary: { ...opEntry('Primary', 'linear').template, exposure: 0.2 } }] }] }
  let ctx = await withSky()
  ctx = { ...ctx, document: { ...ctx.document, grade: { layers: [host] } } }
  assert.deepEqual(checkDocument(ctx.document), [])
  const a = success(await run('apply_edits', {
    changes: [
      { set: 'tone.highlights', value: -0.4 },
      { set: 'exposure', value: 0.3, on: 'sky' },
      { set: 'tone.shadows', value: 9 },
    ],
  }, ctx))
  assert.deepEqual(a.document.grade.layers, [host], 'the host\'s layer is never changed')
  assert.deepEqual(a.document.layers.map((n) => n.name), ['agent', 'agent: sky'])
  assert.match(a.warnings.join(' '), /tone.shadows 9 is outside its typical/)
  assert.deepEqual(a.changed, a.document.layers.map((n) => `nodes[${n.uid}]`))
  assert.deepEqual(a.data.edits, a.document.layers.map((node, index) => ({ AddNode: { node, index } })))
  // An edit to a layer that is there is one value of the node with its UID.
  const [photo] = a.document.layers
  const more = success(await run('apply_edits', { changes: [{ set: 'tone.highlights', value: -0.2 }] }, { ...ctx, document: a.document }))
  assert.deepEqual(more.data.edits.map((e) => [e.SetParam.uid, e.SetParam.path.split('/').at(-1), e.SetParam.value]), [[photo.uid, 'highlights', -0.2]])
  // A reset back to identity takes the op, the stage and the layer out.
  const b = success(await run('apply_edits', { changes: [{ reset: 'tone.highlights' }, { reset: 'tone.shadows' }] }, { ...ctx, document: a.document }))
  assert.ok(!b.document.layers.some((n) => n.name === 'agent'))
  assert.deepEqual(b.data.edits, [{ RemoveNode: { uid: photo.uid } }])
  // A whole op, an opacity, a removal.
  const grain = { Grain: { ...opEntry('Grain', 'look').template, amount: 0.2 } }
  const c = success(await run('apply_edits', { changes: [{ put_op: grain, stage: 'look' }, { opacity: 0.5, on: 'sky' }] }, { ...ctx, document: b.document }))
  const layer = (doc, name) => layerOf(doc.layers.find((n) => n.name === name))
  assert.deepEqual(layer(c.document, 'agent').stages.at(-1).ops, [grain])
  assert.equal(c.document.layers[0].uid, photo.uid, 'a layer made again is the same node')
  assert.equal(layer(c.document, 'agent: sky').opacity, 0.5)
  const d = success(await run('apply_edits', { changes: [{ remove_layer: true, on: 'sky' }] }, { ...ctx, document: a.document }))
  assert.ok(!d.document.layers.some((n) => n.name === 'agent: sky'))
  // Refusals, and nothing applied when one change is refused.
  refusal(await run('apply_edits', { changes: [{ set: 'tone.highlights', value: -0.4 }, { set: 'tone.loudness', value: 1 }] }, ctx), 'InvalidInput', 'changes/1/set')
  refusal(await run('apply_edits', { changes: [{ set: 'tone.highlights', value: 'lots' }] }, ctx), 'InvalidInput', 'changes/0/value')
  refusal(await run('apply_edits', { changes: [{ set: 'tone.highlights' }] }, ctx), 'InvalidInput', 'changes/0/value')
  refusal(await run('apply_edits', { changes: [{ set: 'exposure', value: 1, on: 'moon' }] }, ctx), 'UnknownMask', 'changes/0/on')
  refusal(await run('apply_edits', { changes: [{ put_op: { Primary: {} } }] }, ctx), 'InvalidInput', 'changes/0/stage')
  refusal(await run('apply_edits', { changes: [{ set: 'crop.x', value: 0.1 }] }, ctx), 'InvalidInput', 'changes/0/set')
  refusal(await run('apply_edits', { changes: [{ set: 'exposure', value: 1, reset: 'exposure' }] }, ctx), 'InvalidInput', 'changes/0')
})

test('apply_edits with preview renders the new document', async () => {
  const ctx = toolCtx()
  const a = success(await run('apply_edits', { changes: [{ set: 'exposure', value: 0.5 }], preview: true }, ctx))
  assert.equal(a.preview.mime, 'image/png')
  const [{ layers, edits }] = ctx.pixl.renders
  assert.deepEqual(layers.map((n) => n.kind), a.document.layers.map((n) => n.kind))
  assert.deepEqual(layers[0].inputs, [{ port: 'backdrop', from: 's' }], 'over what the grade ends with')
  assert.deepEqual(edits.at(-1), { Connect: { uid: 'f', port: 'image', from: layers[0].uid } }, 'and under the file')
  requestsValid(ctx.pixl)
})

test('enhance: a level with its conditioning and tiling; off; a missing model or strength 0 refused', async () => {
  const ctx = toolCtx()
  const a = success(await run('enhance', { level: 2, strength: 0.8 }, ctx))
  const step = a.document.enhance[0].Model
  const level2 = ctx.models.entry('pixl-enhance-v1').levels.find((l) => l.level === 2)
  assert.deepEqual([step.conditioning, step.tiling, step.strength], [level2.conditioning, level2.tiling, 0.8])
  const b = success(await run('enhance', { level: 0 }, { ...ctx, document: a.document }))
  assert.equal(b.document.enhance.length, 1, 'one enhance step, its level replaced')
  const off = success(await run('enhance', { level: 'off' }, { ...ctx, document: a.document }))
  assert.equal(off.document.enhance, null)
  refusal(await run('enhance', { level: 1 }, toolCtx({ models: fakeModels([]) })), 'MissingModel', 'level')
  refusal(await run('enhance', { level: 1, strength: 0 }, ctx), 'InvalidInput', 'strength')
})

test('denoise: the RGB denoiser as a model step; a RAW with PIXL\'s learned demosaic, PMRID only without it', async () => {
  const a = success(await run('denoise', { strength: 0.6 }, toolCtx()))
  assert.equal(a.document.enhance[0].Model.strength, 0.6)
  refusal(await run('denoise', { strength: 0 }, toolCtx()), 'InvalidInput', 'strength')
  refusal(await run('denoise', { strength: 0.5 }, toolCtx({ models: fakeModels([]) })), 'MissingModel', 'model')
  const info = (cfa) => ({ format: 'dng', width: 6000, height: 4000, orientation: 1, color: 'camera', is_hdr: false, is_raw_mosaic: true, raw_cfa: cfa, gain_map: null, peak_nits: null })
  const raw = { photo: { source: { Path: '/photos/a.dng' }, input: 'Raw', info: info('Bayer') } }
  refusal(await run('denoise', { strength: 1 }, toolCtx(raw)), 'Unsupported', 'raw')
  const scene = { white_balance: 'AsShot', highlights: 'InpaintOpposed', crop: 'Best', denoise: null, resolution: 'Full', colour: 'Container', dng_opcodes: { list1: 'Apply', list2: 'Apply' }, mosaic_denoise: null, demosaic: 'Classic' }
  const classic = newDocument({ color: 'Preserve', raw: { Scene: scene } })
  const ALL = ['pmrid', 'pixl-demosaic-v1-bayer', 'pixl-demosaic-v1-xtrans']

  // The default: the learned demosaic for the photo's filter, told the noise its ref states, no mosaic denoiser beside it.
  const r = success(await run('denoise', { strength: 1 }, toolCtx({ ...raw, models: fakeModels(ALL), document: classic })))
  assert.equal(r.document.raw.Scene.demosaic.Model.cfa, 'Bayer')
  assert.match(r.document.raw.Scene.demosaic.Model.model.Onnx.model_path, /pixl_demosaic_v1_bayer\.onnx$/)
  assert.deepEqual(r.document.raw.Scene.demosaic.Model.noise, { Map: { noise: 'MeasuredGreenFloor' } })
  assert.equal(r.document.raw.Scene.mosaic_denoise, null)
  assert.deepEqual(r.warnings, [])
  assert.equal(r.document.enhance, null, 'no RGB step on a RAW')
  const xt = success(await run('denoise', { strength: 1 }, toolCtx({ photo: { ...raw.photo, info: info('XTrans') }, models: fakeModels(ALL), document: classic })))
  assert.equal(xt.document.raw.Scene.demosaic.Model.cfa, 'XTrans')

  // Already learned: more is enhance's. Off: the classic demosaic, said.
  refusal(await run('denoise', { strength: 1 }, toolCtx({ ...raw, models: fakeModels(ALL), document: r.document })), 'Unsupported', 'raw')
  const off = success(await run('denoise', { strength: 'off' }, toolCtx({ ...raw, models: fakeModels(ALL), document: r.document })))
  assert.equal(off.document.raw.Scene.demosaic, 'Classic')
  assert.equal(off.warnings.length, 1)

  // A trained model with one setting: no strength between.
  refusal(await run('denoise', { strength: 0.5 }, toolCtx({ ...raw, models: fakeModels(ALL), document: classic })), 'InvalidInput', 'strength')

  // Without the learned demosaic: PMRID on a Bayer mosaic, said in warnings; X-Trans refused (PMRID reads Bayer only).
  const p = success(await run('denoise', { strength: 1 }, toolCtx({ ...raw, models: fakeModels(['pmrid']), document: classic })))
  assert.deepEqual(p.document.raw.Scene.mosaic_denoise.noise, 'MeasuredGreenFloor')
  assert.equal(p.document.raw.Scene.demosaic, 'Classic')
  assert.match(p.warnings[0], /PMRID, not PIXL's learned demosaic: the app has not given pixl-demosaic-v1-bayer/)
  assert.equal(success(await run('denoise', { strength: 'off' }, toolCtx({ ...raw, models: fakeModels(['pmrid']), document: p.document }))).document.raw.Scene.mosaic_denoise, null)
  refusal(await run('denoise', { strength: 1 }, toolCtx({ photo: { ...raw.photo, info: info('XTrans') }, models: fakeModels(['pmrid']), document: classic })), 'MissingModel', 'model')
  refusal(await run('denoise', { strength: 1 }, toolCtx({ photo: { ...raw.photo, info: info(null) }, models: fakeModels(ALL), document: classic })), 'Unsupported', 'raw')
})

test('scopes: a spec naming no scope asks the engine for none (it refuses an empty spec)', async () => {
  const base = toolCtx()
  const settings = { ...base.settings, scopes: { waveform: null, vectorscope: null, chromaticity: null } }
  success(await run('scopes', {}, { ...base, settings }))
  assert.equal(base.pixl.renders[0].measures[0].scopes, null)
})

test('describe_photo says how a RAW develops: its demosaic and any mosaic denoiser', async () => {
  const scene = { white_balance: 'AsShot', highlights: 'InpaintOpposed', crop: 'Best', denoise: null, resolution: 'Full', colour: 'Container', dng_opcodes: { list1: 'Apply', list2: 'Apply' }, mosaic_denoise: null, demosaic: { Model: fakeModels(['pixl-demosaic-v1-bayer']).ref('pixl-demosaic-v1-bayer', {}) } }
  const info = { format: 'cr2', width: 6000, height: 4000, orientation: 1, color: 'camera', is_hdr: false, is_raw_mosaic: true, raw_cfa: 'Bayer', gain_map: null, peak_nits: null }
  const d = success(await run('describe_photo', {}, toolCtx({ photo: { source: { Path: '/photos/a.cr2' }, input: 'Raw', info }, document: newDocument({ color: 'Preserve', raw: { Scene: scene } }) })))
  assert.deepEqual(d.data.document.develop, { mode: 'Scene', demosaic: 'pixl-demosaic-v1-bayer', learned: true, mosaic_denoise: null })
  assert.equal(d.data.photo.raw_filter, 'Bayer')
  const jpeg = success(await run('describe_photo', {}, toolCtx()))
  assert.equal(jpeg.data.document.develop, null)
})

test('upscale: a 4× model by name; one the host did not give refused', async () => {
  const a = success(await run('upscale', { model: 'span-x4-ch48' }, toolCtx()))
  assert.equal(a.document.upscaler, null, 'never the request\'s upscaler: Resampler::Ai refuses a grade beside it')
  assert.equal(a.document.enhance.length, 1)
  assert.equal(a.document.enhance[0].Upscale.scale, 4)
  assert.equal(a.document.enhance[0].Upscale.then, null)
  // A model step added after goes before the upscale; a second upscale replaces the first.
  const b = success(await run('enhance', { level: 1 }, { ...toolCtx(), document: a.document }))
  assert.deepEqual(b.document.enhance.map((s) => Object.keys(s)[0]), ['Model', 'Upscale'])
  const c = success(await run('upscale', { model: 'realesr-general-x4v3' }, { ...toolCtx(), document: b.document }))
  assert.deepEqual(c.document.enhance.map((s) => Object.keys(s)[0]), ['Model', 'Upscale'])
  assert.deepEqual(checkDocument(c.document), [])
  const off = success(await run('upscale', { model: 'off' }, { ...toolCtx(), document: c.document })).document
  assert.deepEqual(off.enhance.map((s) => Object.keys(s)[0]), ['Model'])
  refusal(await run('upscale', { model: 'realesr-general-wdn-x4v3' }, toolCtx()), 'MissingModel', 'model')
  refusal(await run('upscale', { model: 'waifu2x' }, toolCtx()), 'InvalidInput', 'model')
})

test('retouch: heal, clone, remove and undo; a heal without a source refused', async () => {
  const ctx = toolCtx()
  const a = success(await run('retouch', { action: 'heal', shape: { circle: { centre: [0.5, 0.5], radius: 0.02 } }, source_offset: [0.05, 0] }, ctx))
  assert.deepEqual(Object.keys(a.document.retouch.steps[0]), ['Heal'])
  assert.deepEqual(a.document.retouch.space, SETTINGS.retouch.space)
  const b = success(await run('retouch', { action: 'remove', shape: { stroke: { points: [[0.1, 0.1], [0.3, 0.2]], radius: 0.01 } } }, { ...ctx, document: a.document }))
  assert.deepEqual(b.document.retouch.steps.map((s) => Object.keys(s)[0]), ['Heal', 'Remove'])
  const c = success(await run('retouch', { action: 'undo_last' }, { ...ctx, document: b.document }))
  assert.equal(c.document.retouch.steps.length, 1)
  refusal(await run('retouch', { action: 'heal', shape: { circle: { centre: [0.5, 0.5], radius: 0.02 } } }, ctx), 'InvalidInput', 'source_offset')
  refusal(await run('retouch', { action: 'clone' }, ctx), 'InvalidInput', 'shape')
  refusal(await run('retouch', { action: 'undo_last' }, ctx), 'InvalidInput', 'action')
  refusal(await run('retouch', { action: 'remove', shape: { circle: { centre: [0.5, 0.5], radius: 0.02 } } }, toolCtx({ models: fakeModels([]) })), 'MissingModel', 'model')
})

test('geometry: crop, ratio, rotate, straighten, upright and the lens; refusals by field', async () => {
  const ctx = toolCtx({ engine: fakeEngine({ tilt }), settings: { ...SETTINGS, lens: null } })
  const a = success(await run('geometry', { crop: [0.1, 0.1, 0.8, 0.8], rotate: 2 }, ctx))
  assert.deepEqual(a.document.framing.crop, { x: 0.1, y: 0.1, width: 0.8, height: 0.8 })
  assert.equal(a.document.framing.outside, 'Crop', 'a turn names what fills the corners: the host\'s')
  const r = success(await run('geometry', { ratio: [1, 1] }, ctx))
  assert.deepEqual(r.document.framing.crop, { x: 0.125, y: 0, width: 0.75, height: 1 })
  const s = success(await run('geometry', { straighten: true }, ctx))
  assert.equal(s.document.framing.transform.rotate, 1.2)
  const u = success(await run('geometry', { upright: { vertical: 0.2 } }, ctx))
  assert.deepEqual([u.document.framing.transform.vertical, u.document.framing.transform.focal], [0.2, 1.1])
  const back = success(await run('geometry', { reset: true }, { ...ctx, document: a.document }))
  assert.deepEqual([back.document.framing.crop, back.document.framing.rotate_degrees, back.document.framing.transform], [null, 0, null])
  refusal(await run('geometry', {}, ctx), 'InvalidInput', 'crop')
  refusal(await run('geometry', { crop: [0.5, 0.5, 0.6, 0.2] }, ctx), 'InvalidInput', 'crop')
  refusal(await run('geometry', { straighten: true }, { ...ctx, engine: fakeEngine({ tilt: { ...tilt, rotate: 7 } }) }), 'OutOfRange', 'straighten')
  refusal(await run('geometry', { straighten: true }, { ...ctx, engine: fakeEngine() }), 'NotFound', 'straighten')
  refusal(await run('geometry', { lens: 'profile' }, ctx), 'MissingProfile', 'lens')
  refusal(await run('geometry', { lens_amount: { distortion: 1 } }, ctx), 'InvalidInput', 'lens_amount')
  refusal(await run('geometry', { crop: null, ratio: [1, 1] }, ctx), 'InvalidInput', 'ratio')
})

test('measure_mask: a found mask\'s shape; a combination or an unknown name refused', async () => {
  const ctx = await withSky()
  const a = success(await run('measure_mask', { mask: 'sky' }, ctx))
  assert.equal(a.data.shape.area_fraction, 0.2)
  assert.equal(a.document, null)
  const both = success(await run('combine', { name: 'two', parts: [{ mask: 'sky', mode: 'add' }, { mask: 'sky', mode: 'add' }] }, ctx))
  refusal(await run('measure_mask', { mask: 'two' }, { ...ctx, document: both.document }), 'Unsupported', 'mask')
  refusal(await run('measure_mask', { mask: 'moon' }, ctx), 'UnknownMask', 'mask')
})

test('compare: two previews, before first, and the change in the light figures', async () => {
  const pixl = fakePixl({ analyzed: [stats(), stats({ luma_mean: 127.5, clipped_high: [0.05, 0.04, 0.02] })] })
  const ctx = toolCtx({ pixl })
  const edited = success(await run('apply_edits', { changes: [{ set: 'exposure', value: 0.5 }] }, ctx))
  const a = success(await run('compare', {}, { ...ctx, document: edited.document }))
  assert.equal(a.preview.length, 2)
  assert.deepEqual([pixl.renders[0].convert.grade, pixl.renders[0].layers], [null, []], 'before is the photo as it came')
  assert.deepEqual(pixl.renders[1].layers.map((n) => n.kind), edited.document.layers.map((n) => n.kind))
  assert.deepEqual([a.data.change.luma_mean, a.data.change.clipped_white], [0.1, 0.02])
  requestsValid(pixl)
  refusal(await run('compare', { before: { color: 'Preserve' } }, ctx), 'InvalidInput', 'before/raw')
})

test('export_proposal: the request the host runs after the user agrees; nothing written', async () => {
  const ctx = toolCtx()
  const a = success(await run('export_proposal', { format: 'JPEG', quality: 92, longest: 2000 }, ctx))
  assert.equal(a.data.needs_confirmation, true)
  assert.equal(a.data.request.convert.encode.Jpeg.quality, 92)
  assert.deepEqual(a.data.request.convert.resize, { Scale: { factor: 0.5 } })
  assert.deepEqual(a.data.request.layers, ctx.document.layers)
  assert.deepEqual(check({ $ref: '#/$defs/ConvertRequest' }, a.data.request.convert, schema), [])
  assert.deepEqual(fs.readdirSync(ctx.workdir), [], 'no file written')
  assert.equal(ctx.pixl.renders.length, 0, 'nothing rendered')
  assert.deepEqual([a.files, a.document], [[], null])
  const bad = refusal(await run('export_proposal', { format: 'BMP' }, ctx), 'InvalidInput', 'format')
  assert.deepEqual(bad.error.valid, ['JPEG', 'PNG'])
  refusal(await run('export_proposal', { format: 'PNG', quality: 80 }, ctx), 'InvalidInput', 'quality')
})

test('an agent names no file the document does not hold: put_op and compare', async () => {
  const ctx = await withSky()
  const masked = (mask) => ({ put_op: { Masked: { mask, opacity: 1, ops: [{ Fill: { color: { r: 1, g: 0, b: 1 }, space: 'Srgb' } }] } }, stage: 'look' })
  const lut = { put_op: { Lut: { lut: { Path: '/home/me/secret.cube' }, amount: 1, out_of_domain: 'Clamp' } }, stage: 'look' }
  const rasters = ['Png', 'Tiff', 'Jxl'].map((format) => ({ [format]: '/home/me/secret' }))
  for (const change of [lut, ...rasters.map((source) => masked(maskJson({ kind: 'plane' }, () => source, 'Nearest')))]) {
    const a = refusal(await run('apply_edits', { changes: [change], preview: true }, ctx), 'NoConsent', 'changes/0/put_op')
    assert.doesNotMatch(JSON.stringify(a), /secret/)
  }
  for (const source of rasters) {
    const overlay = { source, rect: { x: 0, y: 0, width: 1 }, opacity: 1, blend: { mode: 'Normal', space: 'LinearWorking' }, resampler: 'Bilinear' }
    refusal(await run('compare', { before: { ...ctx.document, overlays: [overlay] } }, ctx), 'NoConsent', 'before')
  }
  refusal(await run('compare', { before: { ...ctx.document, layers: 1 } }, ctx), 'InvalidInput', 'before/layers')
  assert.equal(ctx.pixl.renders.length, 0, 'nothing was opened')
  // A plane the document already holds is the agent's to use.
  success(await run('apply_edits', { changes: [masked(ctx.document.masks.sky.mask)] }, ctx))
  success(await run('compare', { before: ctx.document }, ctx))
})

test('reserved and inherited names are no mask, format or field', async () => {
  const ctx = await withSky()
  for (const name of ['photo', '__proto__']) {
    refusal(await run('find', { name, by: 'subject' }, ctx), 'InvalidInput', 'name')
    refusal(await run('combine', { name, parts: [{ mask: 'sky', mode: 'add' }, { mask: 'sky', mode: 'add' }] }, ctx), 'InvalidInput', 'name')
  }
  refusal(await run('apply_edits', { changes: [{ set: 'exposure', value: 1, on: 'constructor' }] }, ctx), 'UnknownMask', 'changes/0/on')
  refusal(await run('export_proposal', { format: 'constructor' }, ctx), 'InvalidInput', 'format')
  refusal(await run('preview', { constructor: 1 }, ctx), 'InvalidInput', 'constructor')
})

test('measure_mask refuses a refined or inverted mask, whose area is no longer stated', async () => {
  const ctx = await withSky()
  for (const edge of [{ invert: true }, { feather: 0.02 }]) {
    const a = success(await run('refine_mask', { mask: 'sky', ...edge }, ctx))
    assert.deepEqual([a.document.masks.sky.area, a.document.masks.sky.bounds], [null, null])
    refusal(await run('measure_mask', { mask: 'sky' }, { ...ctx, document: a.document }), 'Unsupported', 'mask')
  }
})

test('preview of a crop: no denser than the uncropped frame without consent', async () => {
  // 4000 × 3000 into 1024: the frame's factor is 0.256; the 600 × 450 crop fits unscaled.
  for (const [full_resolution, resize] of [[false, { Scale: { factor: 0.256 } }], [true, 'None']]) {
    const ctx = toolCtx({ consent: { full_resolution } })
    const cropped = success(await run('geometry', { crop: [0.4, 0.4, 0.15, 0.15] }, ctx))
    success(await run('preview', {}, { ...ctx, document: cropped.document }))
    assert.deepEqual(ctx.pixl.renders[0].convert.resize, resize)
  }
})

test('an engine error without a field names the request field it is wholly about, else none', async () => {
  const { fromError } = require('../tools/answer')
  assert.equal(fromError(pixlError('TooLarge', 'limits', 'too big')).error.field, 'limits')
  assert.equal(fromError(pixlError('FormatMismatch', null, 'a PNG, not a JPEG')).error.field, 'input')
  assert.equal(fromError(pixlError('EncoderUnavailable', null, 'no AVIF')).error.field, 'encode')
  assert.equal(fromError(pixlError('Metadata', null, 'XMP too long')).error.field, 'metadata')
  assert.equal(fromError(pixlError('Grade', null, 'stage')).error.field, null)
  assert.throws(() => fromError(new RangeError('a bug')), /a bug/)
})

test('forModel: no document, no files, no request, no local path; the previews as images', async () => {
  const { forModel } = require('..')
  const ctx = toolCtx()
  const exp = await run('export_proposal', { format: 'JPEG' }, ctx)
  const m = forModel(exp, ctx)
  assert.ok(!m.text.includes('/photos/beach.jpg') && !m.text.includes('"request"'))
  assert.equal(JSON.parse(m.text).data.needs_confirmation, true)
  const edited = await run('apply_edits', { changes: [{ set: 'exposure', value: 0.5 }], preview: true }, ctx)
  const e = forModel(edited, ctx)
  assert.ok(!('document' in JSON.parse(e.text)) && !('files' in JSON.parse(e.text)) && !('edits' in JSON.parse(e.text).data))
  assert.deepEqual(e.images.map((i) => i.mimeType), ['image/png'])
  assert.equal(Buffer.from(e.images[0].data, 'base64').toString(), edited.preview.image.toString())
  const io = { ok: false, error: { code: 'Io', field: null, message: `cannot read ${ctx.workdir}/x.png and /photos/beach.jpg`, valid: null }, next: [] }
  assert.equal(JSON.parse(forModel(io, ctx).text).error.message, 'cannot read <workdir>/x.png and <photo>')
})
