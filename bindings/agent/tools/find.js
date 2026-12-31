'use strict'
// Find and mask: a language model names what or where; PIXL's own models draw
// the mask; code checks it against a second, independent finder (the ladder
// and the cascade, as the human path's) and the agent reads the overlay.

const { ok, refuse, Refusal } = require('./answer')
const { writeFile, maskRecord, needCtx } = require('./common')
const { syncMaskLayer } = require('./grade')
const { layerEdits, touched } = require('../graph')
const { findAll, NAMED_PLANES } = require('../auto')
const { route } = require('../route')
const { checkTarget } = require('../target')
const { maskJson } = require('../engine')
const { FACE_PARTS } = require('../workers')
const { check } = require('../schema-check')
const { LOOK } = require('../controls')
const { copy } = require('../document')
const schema = require('../manifest/engine.schema.json')

const NAME = { type: 'string', minLength: 1, maxLength: 40 }
const REGIONS = NAMED_PLANES.map((p) => p.label)
const STATUS_RANK = { pass: 0, unconfirmed: 1, flag: 2 }

/** What each way of finding needs, by roster id: any one of `any`, and all of `all`. */
const FINDS = [
  { by: 'region', what: 'sky, vegetation, water (DINOv2 ADE20K); hair, face, skin, clothes (Selfie Multiclass), each checked against SAM 3\'s phrase where given', any: ['dinov2-s-ade', 'selfie-multiclass'] },
  { by: 'subject', what: 'the photo\'s main subject (the subject plane)', any: ['u2netp'] },
  { by: 'phrase', what: 'anything named in a few words ("the red car"), by SAM 3 or EfficientSAM3', any: ['sam3', 'efficientsam3-ev-m'] },
  { by: 'box', what: 'whatever is inside a box, by SAM 2.1', any: ['sam2-1-hiera-tiny'] },
  { by: 'point', what: 'the thing under one or more clicks, by SAM 2.1', any: ['sam2-1-hiera-tiny'] },
  { by: 'face_part', what: `a face's part (${Object.keys(FACE_PARTS).join(', ')}), every face, by Face Mesh`, all: ['face-mesh-v2', 'yunet-2023mar'] },
]

const listFinders = {
  name: 'list_finders',
  title: 'List the ways to find',
  description: 'The ways find can select part of the photo (by region, subject, phrase, box, point or face part), what each finds, and whether the app has its model.',
  input_schema: { type: 'object', properties: {}, additionalProperties: false },
  async run(input, ctx) {
    needCtx(ctx, 'list_finders', ['models'])
    const data = FINDS.map((f) => ({
      by: f.by,
      what: f.what,
      available: f.any ? f.any.some((id) => ctx.models.has(id)) : f.all.every((id) => ctx.models.has(id)),
    }))
    const can = data.filter((d) => d.available).map((d) => d.by)
    return ok({ summary: `find can select by ${can.join(', ') || 'nothing: no finder model was given'}.`, data })
  },
}

/**
 * Names no mask may take: `photo` is apply_edits' whole-photo target, and
 * `__proto__` is no key a JSON copy keeps.
 */
const RESERVED = ['photo', '__proto__']

function maskName(name) {
  if (RESERVED.includes(name)) throw new Refusal('InvalidInput', 'name', `"${name}" is reserved; give the mask another name`)
}

/** The layer of mask `name` given its new JSON; what that touched, besides the mask itself. */
function maskEdits(ctx, doc, name) {
  syncMaskLayer(doc, name, doc.masks[name].mask)
  return layerEdits(ctx.document.layers, doc.layers).map(touched)
}

/** The target `input` asks for, or a refusal naming the input field. */
function targetOf(input) {
  const need = (field) => {
    if (input[field] === undefined) throw new Refusal('InvalidInput', field, `by "${input.by}" needs ${field}`)
  }
  let t
  switch (input.by) {
    case 'region':
      need('region')
      t = route({ label: input.region, intent: '', subject: false })
      break
    case 'subject':
      t = { label: 'subject', intent: '', subject: true, prompt: null, box: null, finder: 'subject', kind: 'thing', partner: null, partner_prompt: null, fallback: null, route: 'the subject plane' }
      break
    case 'phrase':
      need('phrase')
      t = route({ label: input.phrase, intent: '', subject: false })
      if (!t) throw new Refusal('InvalidInput', 'phrase', `"${input.phrase}" names a tool or the whole photo, not a thing in it`)
      break
    case 'box':
      need('box')
      t = { label: input.name, finder: 'box', prompt: null, box: input.box, intent: '', subject: false }
      break
    case 'point':
      need('points')
      t = { label: input.name, finder: 'point', prompt: null, box: null, points: input.points, intent: '', subject: false }
      break
    case 'face_part':
      need('part')
      t = { label: input.name, finder: 'face_part', prompt: input.part, box: null, intent: '', subject: false }
      break
  }
  const plain = { label: t.label, finder: t.finder, prompt: t.prompt, box: t.box, ...(t.points ? { points: t.points } : {}), intent: t.intent, subject: t.subject }
  const problems = checkTarget(plain)
  if (problems.length) throw new Refusal('InvalidInput', problems[0].path.slice(1) || 'by', problems[0].message)
  return { ...t, label: input.name }
}

const find = {
  name: 'find',
  title: 'Find and mask',
  description:
    'Select part of the photo and keep it as a named mask, which apply_edits can then edit on its own. by: "region" (sky, vegetation, water, hair, face, skin, clothes), "subject", "phrase" (a few words, e.g. "the red car"), "box" ([x, y, w, h], fractions 0–1), "point" ([[x, y], …] clicks on it) or "face_part" (eyes, lips, brows…). A second, independent finder checks the mask: status "pass" (confirmed), "unconfirmed" (looks right, nothing confirmed it) or "flag" (uncertain). Check the overlay; if it is wrong, try other words or a box.',
  input_schema: {
    type: 'object',
    properties: {
      name: NAME,
      by: { enum: FINDS.map((f) => f.by) },
      region: { enum: REGIONS },
      phrase: { type: 'string', minLength: 1, maxLength: 80 },
      box: { type: 'array', items: { type: 'number', minimum: 0, maximum: 1 }, minItems: 4, maxItems: 4 },
      points: { type: 'array', minItems: 1, maxItems: 16, items: { type: 'array', minItems: 2, maxItems: 2, items: { type: 'number', minimum: 0, maximum: 1 } } },
      part: { enum: Object.keys(FACE_PARTS) },
      overlay: { type: 'boolean' },
    },
    required: ['name', 'by'],
    additionalProperties: false,
  },
  async run(input, ctx) {
    needCtx(ctx, 'find', ['engine', 'document', 'workdir'])
    maskName(input.name)
    const target = targetOf(input)
    const [object] = await findAll(ctx.engine, [target], null, ctx.signal || null)
    if (!object.mask) {
      const missing = object.attempts.filter((a) => a.missing_model)
      if (missing.length && object.attempts.every((a) => a.result === 'skipped' || a.missing_model)) {
        return refuse({ code: 'MissingModel', field: 'by', message: missing[0].error, next: [{ tool: 'list_finders', why: 'see which ways of finding the app has' }] })
      }
      const errors = object.attempts.filter((a) => a.error).map((a) => a.error)
      return refuse({ code: 'NotFound', field: 'by', message: `nothing found${errors.length ? `: ${errors[errors.length - 1]}` : ''}`, next: [{ tool: 'find', why: 'try other words, a box or a click' }] })
    }
    const doc = copy(ctx.document)
    let file = null
    const rasterRef = (m) => {
      file = writeFile(ctx, m.png, 'png')
      return { Png: file }
    }
    const record = {
      mask: maskJson(object.mask, rasterRef, 'Bilinear'),
      kind: object.mask.kind,
      file,
      status: object.status,
      found_by: object.found_by,
      checks: object.checks.map((c) => ({ name: c.name, result: c.result, ...(c.reason ? { reason: c.reason } : {}) })),
      area: object.shape ? object.shape.area_fraction : null,
      bounds: object.bounds,
    }
    const replaced = Object.hasOwn(doc.masks, input.name)
    doc.masks[input.name] = record
    const changed = [`/masks/${input.name}`, ...maskEdits(ctx, doc, input.name)]
    const overlay = input.overlay === false ? null : await ctx.engine.overlay({ mask: object.mask })
    const said = { pass: 'confirmed by a second finder', unconfirmed: 'found, but nothing independent confirmed it: check the overlay', flag: 'uncertain: no attempt passed its checks' }[object.status]
    return ok({
      summary: `Mask "${input.name}"${record.area !== null ? `, ${(record.area * 100).toFixed(1)}% of the photo,` : ''} ${said}.`,
      data: { name: input.name, status: record.status, area: record.area, bounds: record.bounds, found_by: record.found_by, checks: record.checks, attempts: object.attempts.length },
      document: doc,
      changed,
      preview: overlay,
      files: file ? [file] : [],
      warnings: [...(replaced ? [`replaced the earlier mask "${input.name}"`] : []), ...(object.status === 'flag' ? ['the mask is uncertain: look at the overlay before editing with it'] : [])],
      next: [{ tool: 'apply_edits', why: `edit "${input.name}" on its own` }, { tool: 'refine_mask', why: 'soften, grow or snap its edge' }],
    })
  },
}

const MODES = { add: 'Add', subtract: 'Subtract', intersect: 'Intersect' }

const combine = {
  name: 'combine',
  title: 'Combine masks',
  description:
    'A new named mask from others: the first part, then each next one added (union), subtracted or intersected, in order. E.g. the subject minus its hair. Combine before refining: a refined or inverted mask cannot be a part.',
  input_schema: {
    type: 'object',
    properties: {
      name: NAME,
      parts: {
        type: 'array',
        minItems: 2,
        maxItems: 8,
        items: { type: 'object', properties: { mask: NAME, mode: { enum: Object.keys(MODES) } }, required: ['mask', 'mode'], additionalProperties: false },
      },
    },
    required: ['name', 'parts'],
    additionalProperties: false,
  },
  async run(input, ctx) {
    needCtx(ctx, 'combine', ['document'])
    maskName(input.name)
    const doc = copy(ctx.document)
    const components = []
    let space = null
    let status = 'pass'
    input.parts.forEach((part, i) => {
      const at = `parts/${i}`
      const rec = maskRecord(doc, part.mask, `${at}/mask`)
      if (rec.mask.invert || rec.mask.edge) throw new Refusal('InvalidInput', `${at}/mask`, `"${part.mask}" is refined or inverted; combine first, then refine`)
      if (i === 0 && part.mode !== 'add') throw new Refusal('InvalidInput', `${at}/mode`, 'the first part is the base: its mode is "add"', ['add'])
      const comps = rec.mask.components
      const union = comps.every((c) => c.mode === 'Add')
      // Each component combines into what came before, so a part that is not
      // a plain union only composes exactly as the first, or as one component.
      if (i > 0 && part.mode === 'intersect' && comps.length !== 1) throw new Refusal('InvalidInput', `${at}/mask`, `"${part.mask}" has ${comps.length} components; only a one-component mask can be intersected`)
      if (i > 0 && !union) throw new Refusal('InvalidInput', `${at}/mask`, `"${part.mask}" is itself a combination with subtraction or intersection; only a union can follow the first part`)
      for (const c of comps) components.push(i === 0 ? c : { ...c, mode: MODES[part.mode] })
      if (rec.mask.space) {
        if (space && JSON.stringify(space) !== JSON.stringify(rec.mask.space)) throw new Refusal('InvalidInput', `${at}/mask`, 'the parts read the picture in different spaces')
        space = rec.mask.space
      }
      if (STATUS_RANK[rec.status] > STATUS_RANK[status]) status = rec.status
    })
    const mask = { components, edge: null, invert: false, space }
    const problems = check({ $ref: '#/$defs/Mask' }, mask, schema)
    if (problems.length) throw new Refusal('InvalidInput', 'parts', `the combined mask is not one the engine takes: ${problems[0].path} ${problems[0].message}`)
    const replaced = Object.hasOwn(doc.masks, input.name)
    doc.masks[input.name] = { mask, kind: 'combined', file: null, status, found_by: { combined: input.parts }, checks: [], area: null, bounds: null }
    return ok({
      summary: `Mask "${input.name}" combines ${input.parts.map((p) => `${p.mode} ${p.mask}`).join(', ')}; it is as sure as its least sure part (${status}).`,
      data: { name: input.name, status, components: components.length },
      document: doc,
      changed: [`/masks/${input.name}`, ...maskEdits(ctx, doc, input.name)],
      warnings: replaced ? [`replaced the earlier mask "${input.name}"`] : [],
      next: [{ tool: 'apply_edits', why: `edit "${input.name}"` }],
    })
  },
}

const refineMask = {
  name: 'refine_mask',
  title: 'Refine a mask\'s edge',
  description:
    'Change a named mask\'s edge: feather (blur, a fraction of the shorter side, typical 0–0.05), shift (out > 0 or in < 0, a fraction of the shorter side, typical ±0.02), grow (the same, with square corners and before the feather, −0.5–0.5), smooth (0–1, takes jaggies out), contrast (0–1, hardens a soft edge), invert, or refine (snap to the picture\'s edges: the engine\'s Refine, e.g. {"Guided": …}; null removes it). Layers using the mask follow it.',
  input_schema: {
    type: 'object',
    properties: {
      mask: NAME,
      feather: { type: 'number', minimum: 0, maximum: 0.5 },
      shift: { type: 'number' },
      grow: { type: 'number', minimum: -0.5, maximum: 0.5 },
      smooth: { type: 'number' },
      contrast: { type: 'number' },
      invert: { type: 'boolean' },
      refine: { type: ['object', 'null'] },
    },
    required: ['mask'],
    additionalProperties: false,
  },
  async run(input, ctx) {
    needCtx(ctx, 'refine_mask', ['document'])
    const keys = ['feather', 'shift', 'grow', 'smooth', 'contrast', 'invert', 'refine'].filter((k) => input[k] !== undefined)
    if (!keys.length) throw new Refusal('InvalidInput', 'mask', 'say what to change: feather, shift, grow, smooth, contrast, invert or refine')
    const doc = copy(ctx.document)
    const rec = maskRecord(doc, input.mask, 'mask')
    if (input.refine !== undefined && input.refine !== null) {
      const problems = check({ $ref: '#/$defs/Refine' }, input.refine, schema)
      if (problems.length) throw new Refusal('InvalidInput', `refine${problems[0].path === '/' ? '' : problems[0].path}`, problems[0].message)
    }
    const edge = rec.mask.edge || { grow: 0, smooth: 0, feather: { radius: 0, edge: 'Extend' }, contrast: 0, shift: 0, refine: null }
    if (input.feather !== undefined) edge.feather = { ...edge.feather, radius: input.feather }
    for (const k of ['shift', 'grow', 'smooth', 'contrast', 'refine']) if (input[k] !== undefined) edge[k] = input[k]
    const plain = edge.grow === 0 && edge.smooth === 0 && edge.feather.radius === 0 && edge.contrast === 0 && edge.shift === 0 && edge.refine === null
    rec.mask.edge = plain ? null : edge
    if (input.invert !== undefined) rec.mask.invert = input.invert
    // The area and bounds are the plane's: a changed edge or an inversion leaves them unsaid.
    if (rec.mask.edge || rec.mask.invert) Object.assign(rec, { area: null, bounds: null })
    // An edge that reads the picture names where it reads it.
    if (edge.refine && !rec.mask.space) rec.mask.space = LOOK
    const problems = check({ $ref: '#/$defs/Mask' }, rec.mask, schema)
    if (problems.length) throw new Refusal('InvalidInput', keys[0], `the refined mask is not one the engine takes: ${problems[0].path} ${problems[0].message}`)
    return ok({
      summary: `Mask "${input.mask}": ${keys.map((k) => `${k} ${JSON.stringify(input[k])}`).join(', ')}.`,
      document: doc,
      changed: [`/masks/${input.mask}/mask`, ...maskEdits(ctx, doc, input.mask)],
      next: [{ tool: 'preview', why: 'see the edit with the new edge' }],
    })
  },
}

module.exports = { listFinders, find, combine, refineMask, FINDS }
