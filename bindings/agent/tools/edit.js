'use strict'
// Edit: every control, non-destructively. Each tool takes the document in and
// gives a new one back; the source is never touched, nothing is written but
// files in the workdir.

const { ok, Refusal } = require('./answer')
const { maskRecord, needCtx, shownSize, renderPreview, modelOf } = require('./common')
const { PHOTO, layerName, findLayer, ensureLayer, ensureStage, findOp, putOp, dropOp, tidy, variantOf, same } = require('./grade')
const { catalogue, control, GROUPS, OPS } = require('../controls')
const { check } = require('../schema-check')
const { copy, layerProblems } = require('../document')
const { layerEdits, layerOf, touched } = require('../graph')
const { hostPaths, holdPaths } = require('../project')
/** The tilt straighten levels, in degrees: a small correction, never a turn. */
const LEVEL = Object.freeze({ min: 0.5, max: 3 })

/** suggest_upright's Level transform as a roll only: pitch and yaw are upright's. */
const levelTransform = (tilt) => ({ vertical: 0, horizontal: 0, rotate: tilt.rotate, focal: tilt.focal, aspect: 0, scale: 1, offset: { x: 0, y: 0 } })
const schema = require('../manifest/engine.schema.json')

const NAME = { type: 'string', minLength: 1, maxLength: 40 }
const ON = { type: 'string', minLength: 1, maxLength: 40 }

// ── list_controls ────────────────────────────────────────────────────────────

const listControls = {
  name: 'list_controls',
  title: 'List the controls',
  description:
    'Every control the app has, with its unit, the value that changes nothing (identity), the range people usually use (typical: advisory, never a limit) and what it does. Ask for one group (light, colour, detail, effects, structure, geometry, lens, ai, retouch) or search a word ("highlights", "warm"); with neither you get the groups and their counts. Grade controls are set with apply_edits; the rest name their tool.',
  input_schema: {
    type: 'object',
    properties: { group: { enum: GROUPS }, search: { type: 'string', minLength: 2, maxLength: 40 } },
    additionalProperties: false,
  },
  async run(input) {
    const all = catalogue()
    if (!input.group && !input.search) {
      const groups = GROUPS.map((g) => ({ group: g, controls: all.filter((c) => c.group === g).length, ops: [...new Set(all.filter((c) => c.group === g).map((c) => c.op || c.tool))] }))
      return ok({ summary: `${all.length} controls in ${GROUPS.length} groups; ask for a group or search a word.`, data: groups })
    }
    const word = input.search ? input.search.toLowerCase() : null
    const hits = all.filter((c) => (!input.group || c.group === input.group) && (!word || `${c.id} ${c.description}`.toLowerCase().includes(word)))
    const data = hits.map((c) => ({ id: c.id, kind: c.kind, unit: c.unit, identity: c.identity, typical: c.typical, step: c.step, ...(c.tool ? { tool: c.tool } : {}), ...(c.whole_op ? { whole_op: true } : {}), description: c.description }))
    return ok({
      summary: `${hits.length} control${hits.length === 1 ? '' : 's'}${input.group ? ` in ${input.group}` : ''}${word ? ` matching "${input.search}"` : ''}.`,
      data,
      next: [{ tool: 'apply_edits', why: 'set them' }],
    })
  },
}

// ── apply_edits ──────────────────────────────────────────────────────────────

/** The schema of the field a grade control sets, from the engine's. */
function fieldSchema(c) {
  const branch = schema.$defs.GradeOp.oneOf.find((b) => b.required && b.required[0] === c.op)
  const body = branch.properties[c.op]
  let props = body.$ref ? schema.$defs[body.$ref.split('/').pop()].properties : body.properties
  let p = props[c.path[0]]
  if (c.path.length === 2) {
    const ref = (p.$ref || '').split('/').pop()
    props = schema.$defs[ref].properties
    p = props[c.path[1]]
  }
  return p
}

/** A value for control `c` checked against the engine's field, or a refusal naming `at`. */
function checkValue(c, value, at) {
  const problems = check(fieldSchema(c), value, schema, '')
  if (problems.length) throw new Refusal('InvalidInput', `${at}${problems[0].path === '/' ? '' : problems[0].path}`, `${c.id}: ${problems[0].message}`, c.typical ? { typical: c.typical, unit: c.unit } : null)
}

/** Outside the typical range: a warning, never a refusal (hints never refuse). */
function outside(c, value) {
  if (!c.typical) return null
  const [lo, hi] = c.typical
  const values = typeof value === 'number' ? [value] : value && typeof value === 'object' && 'r' in value ? [value.r, value.g, value.b] : []
  return values.some((v) => v < lo || v > hi) ? `${c.id} ${JSON.stringify(value)} is outside its typical ${lo}–${hi} ${c.unit || ''}; applied as asked`.trim() : null
}

const CHANGE = {
  type: 'object',
  properties: {
    set: { type: 'string', minLength: 1, maxLength: 80 },
    value: {},
    reset: { type: 'string', minLength: 1, maxLength: 80 },
    put_op: { type: 'object' },
    remove_op: { type: 'string', minLength: 1, maxLength: 40 },
    stage: { enum: ['linear', 'look'] },
    remove_layer: { type: 'boolean' },
    opacity: { type: 'number', minimum: 0, maximum: 1 },
    on: ON,
  },
  additionalProperties: false,
}
// `value: {}` accepts any JSON; schema-check knows no empty schema keyword, so it is checked per control.

/** One change applied to `doc`; its warnings. `given` is what the document given names on the host (`hostPaths`). */
function applyChange(doc, change, i, given) {
  const at = `changes/${i}`
  const on = change.on || PHOTO
  const actions = ['set', 'reset', 'put_op', 'remove_op', 'remove_layer', 'opacity'].filter((k) => change[k] !== undefined)
  if (actions.length !== 1) throw new Refusal('InvalidInput', at, `a change does exactly one of set, reset, put_op, remove_op, remove_layer, opacity; this one has ${actions.length ? actions.join(', ') : 'none'}`)
  const maskJson = on === PHOTO ? null : maskRecord(doc, on, `${at}/on`).mask
  const warnings = []

  if (change.set !== undefined || change.reset !== undefined) {
    const id = change.set ?? change.reset
    const c = control(id)
    if (!c) throw new Refusal('InvalidInput', `${at}/${change.set !== undefined ? 'set' : 'reset'}`, `no control "${id}"; list_controls lists them`)
    if (c.tool) throw new Refusal('InvalidInput', `${at}/set`, `${id} is set with the ${c.tool} tool`)
    if (c.whole_op) throw new Refusal('InvalidInput', `${at}/set`, `${id} is written whole: use put_op with stage "${c.stage}"`)
    const entry = OPS.find((e) => e.op === c.op && e.stage === c.stage)
    if (change.set !== undefined) {
      if (change.value === undefined) throw new Refusal('InvalidInput', `${at}/value`, `set ${id} needs a value`, c.typical ? { typical: c.typical, unit: c.unit } : null)
      checkValue(c, change.value, `${at}/value`)
      const w = outside(c, change.value)
      if (w) warnings.push(w)
    }
    const [field, sub] = c.path
    const held = findOp(doc, on, c.stage, c.op)
    if (change.reset !== undefined && !held) return [`${id} on ${on} was already its identity`]
    const op = held ? held[c.op] : JSON.parse(JSON.stringify(entry.template))
    const value = change.set !== undefined ? change.value : sub ? entry.template[field][sub] : entry.template[field]
    op[field] = sub ? { ...op[field], [sub]: value } : value
    // An op at its template changes nothing: it leaves the document.
    if (same(op, entry.template)) {
      if (held) dropOp(doc, on, c.stage, c.op)
    } else if (!held) putOp(ensureStage(ensureLayer(doc, on, maskJson), c.stage), c.stage, { [c.op]: op })
    return warnings
  }

  if (change.put_op !== undefined) {
    if (!change.stage) throw new Refusal('InvalidInput', `${at}/stage`, 'put_op needs a stage: "linear" or "look"', ['linear', 'look'])
    const problems = check({ $ref: '#/$defs/GradeOp' }, change.put_op, schema, '')
    if (problems.length) throw new Refusal('InvalidInput', `${at}/put_op${problems[0].path === '/' ? '' : problems[0].path}`, problems[0].message)
    const variant = variantOf(change.put_op)
    if (!OPS.some((e) => e.op === variant && e.stage === change.stage)) throw new Refusal('InvalidInput', `${at}/put_op`, `${variant} has no place in a ${change.stage} stage`)
    holdPaths(given, change.put_op, `${at}/put_op`)
    putOp(ensureStage(ensureLayer(doc, on, maskJson), change.stage), change.stage, JSON.parse(JSON.stringify(change.put_op)))
    return warnings
  }

  if (change.remove_op !== undefined) {
    if (!change.stage) throw new Refusal('InvalidInput', `${at}/stage`, 'remove_op needs a stage: "linear" or "look"', ['linear', 'look'])
    if (!findOp(doc, on, change.stage, change.remove_op)) return [`no ${change.remove_op} in the ${change.stage} stage of ${on}`]
    dropOp(doc, on, change.stage, change.remove_op)
    return warnings
  }

  if (change.remove_layer !== undefined) {
    if (change.remove_layer !== true) throw new Refusal('InvalidInput', `${at}/remove_layer`, 'remove_layer is true or absent', [true])
    if (!findLayer(doc, on)) return [`no agent layer for ${on}`]
    doc.layers = doc.layers.filter((n) => layerOf(n).name !== layerName(on))
    return warnings
  }

  // opacity
  const layer = findLayer(doc, on)
  if (!layer) throw new Refusal('InvalidInput', `${at}/on`, `no agent layer for ${on}: set a control on it first`)
  layer.opacity = change.opacity
  return warnings
}

const applyEdits = {
  name: 'apply_edits',
  title: 'Apply edits',
  description:
    'Change the edit, as one batch (all applied or none). Each change: {set: control id, value, on?}, {reset: id, on?}, {put_op: a whole grade op as the engine\'s JSON, stage: "linear"|"look", on?}, {remove_op: op name, stage, on?}, {opacity: 0–1, on} or {remove_layer: true, on}. on is "photo" (default) or a mask name from find. E.g. {set: "tone.highlights", value: -0.4} or {set: "exposure", value: 0.3, on: "sky"}. Your edits sit on top of the user\'s own and never change them. Set preview: true to see the result.',
  input_schema: {
    type: 'object',
    properties: { changes: { type: 'array', minItems: 1, maxItems: 64, items: CHANGE }, preview: { type: 'boolean' } },
    required: ['changes'],
    additionalProperties: false,
  },
  async run(input, ctx) {
    needCtx(ctx, 'apply_edits', ['document'])
    const doc = copy(ctx.document)
    const given = hostPaths(ctx.document)
    const warnings = input.changes.flatMap((change, i) => applyChange(doc, change, i, given))
    tidy(doc)
    const problems = layerProblems(doc.layers)
    if (problems.length) throw new Refusal('InvalidInput', 'changes', `the edits make a grade the engine would refuse: ${problems[0].path} ${problems[0].message}`)
    const edits = layerEdits(ctx.document.layers, doc.layers)
    let preview = null
    if (input.preview === true) {
      const p = await renderPreview({ ...ctx, document: doc }, doc)
      preview = { image: p.image, mime: p.mime }
    }
    return ok({
      summary: `${input.changes.length} change${input.changes.length === 1 ? '' : 's'} applied.`,
      data: { edits },
      document: doc,
      changed: edits.map(touched),
      preview,
      warnings,
      next: preview ? [{ tool: 'compare', why: 'before and after, with the light figures' }] : [{ tool: 'preview', why: 'see the result' }],
    })
  },
}

// ── the models ───────────────────────────────────────────────────────────────

/** The ref a host fills for model `id`, or a MissingModel refusal. */
function modelRef(ctx, id, values) {
  if (!ctx.models.has(id)) throw new Refusal('MissingModel', 'model', `the app has not given the model ${id}`)
  return ctx.models.ref(id, values)
}

/**
 * `doc.enhance` with the step whose model is `ref`'s replaced by `step`
 * (null removes it); where it went. A new step goes before an Upscale step,
 * so noise and artefacts are cleaned before they are enlarged.
 */
function putStep(doc, ref, step) {
  const model = modelOf(ref.model)
  const steps = doc.enhance ? [...doc.enhance] : []
  const i = steps.findIndex((s) => s.Model && modelOf(s.Model.model) === model)
  let at = i
  if (step === null) {
    if (i >= 0) steps.splice(i, 1)
  } else if (i >= 0) steps[i] = step
  else {
    const up = steps.findIndex((s) => s.Upscale)
    at = up >= 0 ? up : steps.length
    steps.splice(at, 0, step)
  }
  doc.enhance = steps.length ? steps : null
  return at
}

const ENHANCER = 'pixl-enhance-v1'
const DENOISER = 'nafnet-sidd-w32'

const enhance = {
  name: 'enhance',
  title: 'Enhance (AI)',
  description:
    'PIXL Enhance, run on the device: level 0 cleans up compression artefacts and halos; 1 also removes noise; 2 also restores mild blur and the softness noise reduction leaves (a RAW\'s "AI sharpening"). strength 0–1 keeps that much of the model\'s answer (1: all of it). level "off" removes it. It costs seconds a photo; preview after.',
  input_schema: {
    type: 'object',
    properties: { level: { enum: [0, 1, 2, 'off'] }, strength: { type: 'number', minimum: 0, maximum: 1 } },
    required: ['level'],
    additionalProperties: false,
  },
  async run(input, ctx) {
    needCtx(ctx, 'enhance', ['document', 'models'])
    const doc = copy(ctx.document)
    if (!ctx.models.has(ENHANCER)) throw new Refusal('MissingModel', 'level', `the app has not given ${ENHANCER}`)
    const levels = ctx.models.entry(ENHANCER).levels
    const level = input.level === 'off' ? levels[0] : levels.find((l) => l.level === input.level)
    const ref = modelRef(ctx, ENHANCER, { conditioning: level.conditioning, tiling: level.tiling })
    if (input.strength === 0) throw new Refusal('InvalidInput', 'strength', 'strength 0 keeps none of the answer: use level "off"', '(0, 1]')
    const step = input.level === 'off' ? null : { Model: { ...ref, strength: input.strength ?? 1 } }
    const i = putStep(doc, ref, step)
    return ok({
      summary: input.level === 'off' ? 'Enhance removed.' : `Enhance at level ${input.level} ("${level.name}"), strength ${input.strength ?? 1}.`,
      document: doc,
      changed: ['/enhance' + (doc.enhance && i >= 0 ? `/${i}` : '')],
      next: [{ tool: 'preview', why: 'see it' }, { tool: 'view_crop', why: 'judge the detail at full size' }],
    })
  },
}

const MOSAIC_DENOISER = 'pmrid'
/** PIXL's learned demosaic per colour filter (probe's `raw_cfa`): a RAW's demosaic and denoise in one, the default on every RAW. */
const LEARNED_DEMOSAIC = Object.freeze({ Bayer: 'pixl-demosaic-v1-bayer', XTrans: 'pixl-demosaic-v1-xtrans' })

/** A RAW's Scene develop, or the refusal for a photo developed without one. */
function sceneOf(raw) {
  if (!raw || !raw.Scene) throw new Refusal('Unsupported', 'raw', 'a RAW\'s denoise runs in its Scene develop; this photo is not developed with one')
  return raw.Scene
}

/**
 * A RAW's denoise, in its develop. On: PIXL's learned demosaic for the
 * photo's filter, told the noise its ref states (measured from the frame),
 * with no mosaic denoiser beside it; PMRID on the classic demosaic only when
 * the host has not given the learned one, or the filter has none (said in
 * `warnings`). Already learned: refused, more is enhance's. Off: the classic
 * demosaic without a denoiser.
 */
function rawDenoise(ctx, doc, off) {
  const scene = sceneOf(doc.raw)
  const learnedNow = !!(scene.demosaic && scene.demosaic.Model)
  if (off) {
    doc.raw = { Scene: { ...scene, demosaic: 'Classic', mosaic_denoise: null } }
    return {
      summary: learnedNow ? 'The RAW now develops with the classic demosaic, without a denoiser.' : 'The RAW\'s mosaic denoise removed.',
      changed: learnedNow ? ['/raw/Scene/demosaic', '/raw/Scene/mosaic_denoise'] : ['/raw/Scene/mosaic_denoise'],
      warnings: learnedNow ? ['PIXL\'s learned demosaic, the default on a RAW, is off: the develop keeps its noise'] : [],
    }
  }
  if (learnedNow) throw new Refusal('Unsupported', 'raw', 'this RAW already develops with PIXL\'s learned demosaic, which denoises its mosaic; for more, use enhance')
  const cfa = ctx.photo.info.raw_cfa ?? null
  const id = cfa ? LEARNED_DEMOSAIC[cfa] : undefined
  if (id && ctx.models.has(id)) {
    doc.raw = { Scene: { ...scene, demosaic: { Model: modelRef(ctx, id, {}) }, mosaic_denoise: null } }
    return { summary: `The RAW now develops with ${id}: demosaic and denoise in one, told the noise measured from the frame.`, changed: ['/raw/Scene/demosaic', '/raw/Scene/mosaic_denoise'], warnings: [] }
  }
  // PMRID reads a Bayer mosaic only.
  if (cfa !== 'Bayer') {
    if (id) throw new Refusal('MissingModel', 'model', `the app has not given ${id}, and PMRID takes a Bayer mosaic only`)
    throw new Refusal('Unsupported', 'raw', 'this sensor\'s filter is not one PIXL demosaics, so neither denoiser can read its mosaic; use enhance')
  }
  needCtx(ctx, 'denoise', ['settings.raw_noise'])
  doc.raw = { Scene: { ...scene, mosaic_denoise: { model: modelRef(ctx, MOSAIC_DENOISER, {}), noise: ctx.settings.raw_noise } } }
  const why = `the app has not given ${id}`
  return { summary: 'The RAW denoised on its mosaic (PMRID), before the classic demosaic.', changed: ['/raw/Scene/mosaic_denoise'], warnings: [`PMRID, not PIXL's learned demosaic: ${why}; it smooths fine detail more`] }
}

const denoise = {
  name: 'denoise',
  title: 'Denoise (AI)',
  description:
    'Remove noise with the shipped AI denoiser. A JPEG, HEIC or PNG: over the photo (strength 0–1 keeps that much of its answer). A RAW: in its develop, with PIXL\'s learned demosaic, which demosaics and denoises in one, told the noise measured from the frame (strength 1 only; a RAW already developed with it is refused: use enhance for more). "off" removes it (a RAW then develops with the classic demosaic). For compression artefacts too, enhance level 1 does both.',
  input_schema: {
    type: 'object',
    properties: { strength: { anyOf: [{ type: 'number', minimum: 0, maximum: 1 }, { enum: ['off'] }] } },
    required: ['strength'],
    additionalProperties: false,
  },
  async run(input, ctx) {
    needCtx(ctx, 'denoise', ['document', 'models', 'photo'])
    if (input.strength === 0) throw new Refusal('InvalidInput', 'strength', 'strength 0 keeps none of the answer: use "off"', '(0, 1] or "off"')
    const off = input.strength === 'off'
    const doc = copy(ctx.document)
    if (ctx.photo.input === 'Raw') {
      // The learned demosaic was trained at one setting (the roster gives it no levels).
      if (!off && input.strength !== 1) throw new Refusal('InvalidInput', 'strength', 'a RAW\'s denoise is a trained model with one setting: 1 or "off"', [1, 'off'])
      const done = rawDenoise(ctx, doc, off)
      const problems = check(schema.$defs.ConvertRequest.properties.raw, doc.raw, schema, '/raw')
      if (problems.length) throw new Refusal('InvalidInput', 'strength', `${problems[0].path} ${problems[0].message}`)
      return ok({ ...done, document: doc, next: [{ tool: 'view_crop', why: 'judge the noise at full size' }] })
    }
    const ref = modelRef(ctx, DENOISER, {})
    const i = putStep(doc, ref, off ? null : { Model: { ...ref, strength: input.strength } })
    return ok({ summary: off ? 'Denoise removed.' : `AI denoise at strength ${input.strength}.`, document: doc, changed: ['/enhance' + (doc.enhance && i >= 0 ? `/${i}` : '')], next: [{ tool: 'view_crop', why: 'judge the noise at full size' }] })
  },
}

const UPSCALERS = ['realesr-general-x4v3', 'realesr-general-wdn-x4v3', 'span-x4-ch48']

const upscale = {
  name: 'upscale',
  title: 'Upscale (AI)',
  description:
    'Enlarge the photo 4× with an AI upscaler, before the look (like Super Resolution: the rest of the edit sees the enlarged photo): "realesr-general-x4v3" (general), "realesr-general-wdn-x4v3" (also denoises), "span-x4-ch48" (fast); or "off". The export\'s size can bring it down again.',
  input_schema: { type: 'object', properties: { model: { enum: [...UPSCALERS, 'off'] } }, required: ['model'], additionalProperties: false },
  async run(input, ctx) {
    needCtx(ctx, 'upscale', ['document', 'models'])
    const doc = copy(ctx.document)
    // The chain's Upscale step, never the request's upscaler: Resampler::Ai
    // refuses a grade in the same request, and the chain's step does not
    // (its output is the frame the rest of the edit sees; its `then` is null,
    // the request's resize takes it anywhere else).
    const steps = (doc.enhance || []).filter((s) => !s.Upscale)
    let ref = null
    if (input.model !== 'off') {
      ref = modelRef(ctx, input.model, {})
      steps.push({ Upscale: { ...ref, then: null } })
    }
    doc.enhance = steps.length ? steps : null
    return ok({ summary: input.model === 'off' ? 'Upscaling removed.' : `Upscaled ${ref.scale}× with ${input.model}.`, document: doc, changed: ['/enhance'] })
  },
}

// ── retouch ──────────────────────────────────────────────────────────────────

const REMOVER = 'migan-512'
const POINT = { type: 'array', items: { type: 'number', minimum: 0, maximum: 1 }, minItems: 2, maxItems: 2 }

/** The engine's SpotShape for a tool's shape. */
function spotShape(shape) {
  if (shape.circle) return { Circle: { centre: { x: shape.circle.centre[0], y: shape.circle.centre[1] }, radius: shape.circle.radius } }
  return { Stroke: { points: shape.stroke.points.map(([x, y]) => ({ x, y })), radius: shape.stroke.radius } }
}

const retouch = {
  name: 'retouch',
  title: 'Retouch',
  description:
    'Fix a spot: "heal" (blend texture from source_offset, for blemishes and dust), "clone" (copy it exactly), "remove" (an AI fills the area: wires, people, signs), or "undo_last". shape is {circle: {centre: [x, y], radius}} or {stroke: {points: [[x, y], …], radius}}, fractions of the photo (radius of the shorter side, typical 0.005–0.05). source_offset [dx, dy] (fractions, −1–1) is where heal and clone copy from. Steps run in order; feather softens the edge.',
  input_schema: {
    type: 'object',
    properties: {
      action: { enum: ['heal', 'clone', 'remove', 'undo_last'] },
      shape: {
        type: 'object',
        properties: {
          circle: { type: 'object', properties: { centre: POINT, radius: { type: 'number', minimum: 0, maximum: 0.5 } }, required: ['centre', 'radius'], additionalProperties: false },
          stroke: { type: 'object', properties: { points: { type: 'array', minItems: 1, maxItems: 4096, items: POINT }, radius: { type: 'number', minimum: 0, maximum: 0.5 } }, required: ['points', 'radius'], additionalProperties: false },
        },
        additionalProperties: false,
      },
      source_offset: { type: 'array', items: { type: 'number', minimum: -1, maximum: 1 }, minItems: 2, maxItems: 2 },
      feather: { type: 'number', minimum: 0, maximum: 0.5 },
      opacity: { type: 'number', minimum: 0, maximum: 1 },
    },
    required: ['action'],
    additionalProperties: false,
  },
  async run(input, ctx) {
    needCtx(ctx, 'retouch', ['document', 'models', 'settings.retouch'])
    const doc = copy(ctx.document)
    if (input.action === 'undo_last') {
      if (!doc.retouch || !doc.retouch.steps.length) throw new Refusal('InvalidInput', 'action', 'there is no retouch step to undo')
      doc.retouch.steps.pop()
      if (!doc.retouch.steps.length) doc.retouch = null
      return ok({ summary: 'The last retouch step removed.', document: doc, changed: ['/retouch'] })
    }
    if (!input.shape || Object.keys(input.shape).length !== 1) throw new Refusal('InvalidInput', 'shape', 'give one shape: circle or stroke')
    const common = { shape: spotShape(input.shape), feather: { radius: input.feather ?? 0, edge: 'Zero' }, opacity: input.opacity ?? 1 }
    let step
    if (input.action === 'remove') {
      if (input.source_offset) throw new Refusal('InvalidInput', 'source_offset', 'remove fills from the model, not from a source')
      step = { Remove: { ...common, refine: null, context: ctx.settings.retouch.remove_context, model: modelRef(ctx, REMOVER, {}) } }
    } else {
      if (!input.source_offset) throw new Refusal('InvalidInput', 'source_offset', `${input.action} copies from a source: give source_offset [dx, dy]`)
      const spot = { ...common, refine: null, source_offset: { x: input.source_offset[0], y: input.source_offset[1] } }
      step = { [input.action === 'heal' ? 'Heal' : 'Clone']: spot }
    }
    const problems = check({ $ref: '#/$defs/RetouchStep' }, step, schema, '')
    if (problems.length) throw new Refusal('InvalidInput', 'shape', `${problems[0].path} ${problems[0].message}`)
    doc.retouch = doc.retouch || { space: ctx.settings.retouch.space, steps: [] }
    doc.retouch.steps.push(step)
    return ok({ summary: `A ${input.action} step added (${doc.retouch.steps.length} in all).`, document: doc, changed: [`/retouch/steps/${doc.retouch.steps.length - 1}`], next: [{ tool: 'view_crop', why: 'check it at full size' }] })
  },
}

// ── geometry ─────────────────────────────────────────────────────────────────

const RECT = { type: ['array', 'null'], items: { type: 'number', minimum: 0, maximum: 1 }, minItems: 4, maxItems: 4 }
const AMOUNT = { type: 'number', minimum: 0, maximum: 2 }
const LENS_PARTS = ['distortion', 'vignetting', 'lateral_ca']

/** The largest centred rectangle of aspect `w : h` in a frame of `size`, as fractions. */
function ratioCrop([w, h], size) {
  const frame = size.width / size.height
  const want = w / h
  return want < frame ? { x: (1 - want / frame) / 2, y: 0, width: want / frame, height: 1 } : { x: 0, y: (1 - frame / want) / 2, width: 1, height: frame / want }
}

const geometry = {
  name: 'geometry',
  title: 'Crop, straighten and correct the lens',
  description:
    'Framing and lens. crop [x, y, w, h] (fractions 0–1, null for none) or ratio [w, h] (the largest centred crop, e.g. [4, 5]); rotate in degrees (−45–45, clockwise); straighten true levels the measured horizon (0.5°–3°); upright {vertical, horizontal, rotate, aspect, scale} corrects perspective (typical ±0.3); lens "profile" applies the lens profile the app has for this photo, "off" removes it; lens_amount {distortion, vignetting, lateral_ca} 0–2 scales it (1 as profiled); reset clears the framing.',
  input_schema: {
    type: 'object',
    properties: {
      crop: RECT,
      ratio: { type: 'array', items: { type: 'number', minimum: 0.01, maximum: 100 }, minItems: 2, maxItems: 2 },
      rotate: { type: 'number', minimum: -45, maximum: 45 },
      straighten: { type: 'boolean' },
      upright: {
        type: 'object',
        properties: { vertical: { type: 'number' }, horizontal: { type: 'number' }, rotate: { type: 'number' }, aspect: { type: 'number' }, scale: { type: 'number' } },
        additionalProperties: false,
      },
      lens: { enum: ['profile', 'off'] },
      lens_amount: { type: 'object', properties: { distortion: AMOUNT, vignetting: AMOUNT, lateral_ca: AMOUNT }, additionalProperties: false },
      reset: { type: 'boolean' },
    },
    additionalProperties: false,
  },
  async run(input, ctx) {
    needCtx(ctx, 'geometry', ['document', 'photo.info', 'settings.framing'])
    const keys = Object.keys(input)
    if (!keys.length) throw new Refusal('InvalidInput', 'crop', 'say what to change: crop, ratio, rotate, straighten, upright, lens, lens_amount or reset')
    if (input.crop !== undefined && input.ratio !== undefined) throw new Refusal('InvalidInput', 'ratio', 'give crop or ratio, not both')
    if (input.straighten !== undefined && input.upright !== undefined) throw new Refusal('InvalidInput', 'upright', 'straighten and upright both set the perspective transform; give one')
    const doc = copy(ctx.document)
    const f = ctx.settings.framing
    const framing = doc.framing ? { ...doc.framing } : { orientation: f.orientation, crop: null, outside: null, rotate_degrees: 0, rotate_resampler: f.rotate_resampler, transform: null }
    const changed = new Set()
    if (input.reset === true) Object.assign(framing, { crop: null, rotate_degrees: 0, transform: null })
    if (input.crop !== undefined) {
      if (input.crop && (input.crop[2] <= 0 || input.crop[3] <= 0 || input.crop[0] + input.crop[2] > 1 || input.crop[1] + input.crop[3] > 1)) {
        throw new Refusal('InvalidInput', 'crop', 'must be a non-empty rectangle inside the photo', '[x, y, width, height], each 0–1, x + width ≤ 1, y + height ≤ 1')
      }
      framing.crop = input.crop ? { x: input.crop[0], y: input.crop[1], width: input.crop[2], height: input.crop[3] } : null
    }
    if (input.ratio !== undefined) framing.crop = ratioCrop(input.ratio, shownSize(ctx.photo.info))
    if (input.rotate !== undefined) framing.rotate_degrees = input.rotate
    if (input.straighten !== undefined || input.upright !== undefined) {
      if (input.straighten === false) framing.transform = null
      else {
        needCtx(ctx, 'geometry', ['engine'])
        const tilt = await ctx.engine.tilt()
        const field = input.straighten !== undefined ? 'straighten' : 'upright'
        if (!tilt) throw new Refusal('NotFound', field, 'no horizon or vertical lines were measured to correct by')
        if (input.straighten === true) {
          const roll = Math.abs(tilt.rotate)
          if (roll < LEVEL.min || roll > LEVEL.max) throw new Refusal('OutOfRange', 'straighten', `the measured tilt is ${roll.toFixed(2)}°; straighten levels ${LEVEL.min}°–${LEVEL.max}° (use rotate for more)`, [LEVEL.min, LEVEL.max])
          framing.transform = levelTransform(tilt)
        } else {
          // The measured focal and roll, with the perspective asked for.
          const t = framing.transform || levelTransform(tilt)
          framing.transform = { ...t, ...input.upright }
        }
      }
    }
    for (const k of ['crop', 'ratio', 'rotate', 'straighten', 'upright', 'reset']) if (input[k] !== undefined) changed.add('/framing')
    const turned = framing.rotate_degrees !== 0 || framing.transform !== null
    framing.outside = turned ? f.outside : null
    if (changed.has('/framing')) {
      const neutral = framing.crop === null && !turned && framing.orientation === f.orientation
      doc.framing = neutral && ctx.document.framing === null ? null : framing
    }
    if (input.lens !== undefined || input.lens_amount !== undefined) {
      if (input.lens === 'off') {
        if (input.lens_amount) throw new Refusal('InvalidInput', 'lens_amount', 'the lens correction is being removed')
        doc.lens = null
      } else {
        if (input.lens === 'profile') {
          needCtx(ctx, 'geometry', ['settings.lens'])
          if (ctx.settings.lens === null) throw new Refusal('MissingProfile', 'lens', 'the app has no lens profile for this photo')
          doc.lens = JSON.parse(JSON.stringify(ctx.settings.lens))
        }
        if (input.lens_amount) {
          if (!doc.lens) throw new Refusal('InvalidInput', 'lens_amount', 'there is no lens correction to scale: apply lens "profile" first')
          for (const part of LENS_PARTS) {
            if (input.lens_amount[part] === undefined) continue
            if (!doc.lens[part]) throw new Refusal('InvalidInput', `lens_amount/${part}`, `the lens profile has no ${part} correction`)
            doc.lens[part] = { ...doc.lens[part], amount: input.lens_amount[part] }
          }
        }
      }
      changed.add('/lens')
    }
    const problems = [
      ...check({ anyOf: [{ $ref: '#/$defs/Framing' }, { type: 'null' }] }, doc.framing, schema, '/framing'),
      ...check({ anyOf: [{ $ref: '#/$defs/LensCorrection' }, { type: 'null' }] }, doc.lens, schema, '/lens'),
    ]
    if (problems.length) throw new Refusal('InvalidInput', keys[0], `${problems[0].path} ${problems[0].message}`)
    const said = []
    if (changed.has('/framing')) {
      const c = doc.framing && doc.framing.crop
      said.push(c ? `crop ${[c.x, c.y, c.width, c.height].map((v) => Number(v.toFixed(4))).join(', ')}` : 'no crop', `rotate ${framing.rotate_degrees}°`)
      if (framing.transform) said.push(`perspective ${JSON.stringify({ vertical: framing.transform.vertical, horizontal: framing.transform.horizontal, rotate: Number(framing.transform.rotate.toFixed(2)) })}`)
    }
    if (changed.has('/lens')) said.push(doc.lens ? 'lens corrected' : 'no lens correction')
    return ok({
      summary: `Geometry: ${said.join(', ')}.`,
      document: doc,
      changed: [...changed],
      next: [{ tool: 'preview', why: 'see the framing' }],
    })
  },
}

module.exports = { listControls, applyEdits, enhance, denoise, upscale, retouch, geometry }
