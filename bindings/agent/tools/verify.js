'use strict'
// Verify: a mask's shape, and before against after.

const fs = require('node:fs')
const { ok, Refusal } = require('./answer')
const { renderPreview, lightTap, maskRecord, needCtx } = require('./common')
const { lightOf, UNEDITED } = require('./look')
const { checkDocument, ENGINE_FIELDS } = require('../document')
const { hostPaths, holdPaths } = require('../project')

const NAME = { type: 'string', minLength: 1, maxLength: 40 }

const measureMask = {
  name: 'measure_mask',
  title: 'Measure a mask',
  description:
    'A named mask\'s shape: the share of the photo it covers, how many separate pieces, the largest piece\'s share, holes, its bounds, and where depth changes along its edge when the app gave a depth model. For a mask find made, before any refine_mask edge or inversion (a combined one: measure its parts).',
  input_schema: { type: 'object', properties: { mask: NAME }, required: ['mask'], additionalProperties: false },
  async run(input, ctx) {
    needCtx(ctx, 'measure_mask', ['engine', 'document'])
    const rec = maskRecord(ctx.document, input.mask, 'mask')
    if (rec.mask.invert || rec.mask.edge) throw new Refusal('Unsupported', 'mask', `"${input.mask}" is refined or inverted, which its plane does not show; measure it before refining`)
    if (!rec.file) throw new Refusal('Unsupported', 'mask', `"${input.mask}" is ${rec.kind === 'combined' ? 'a combination' : 'made of outlines'}, not one plane; measure the masks it was made from`)
    const threshold = (rec.found_by && rec.found_by.threshold) ?? 0.5
    const depth = await ctx.engine.depth(ctx.signal)
    const report = await ctx.engine.measure({ png: fs.readFileSync(rec.file), threshold, compare: [], depth })
    const s = report.shape
    return ok({
      summary: `"${input.mask}" covers ${(s.area_fraction * 100).toFixed(1)}% in ${s.components} piece${s.components === 1 ? '' : 's'}.`,
      data: { shape: s, depth: report.depth || null, threshold },
    })
  },
}

/** The document as the photo came: the develop and the framing kept, every look and model field cleared. */
const original = (doc) => ({ ...doc, ...UNEDITED })

const DELTAS = ['luma_mean', 'mean_saturation']

const compare = {
  name: 'compare',
  title: 'Compare before and after',
  description:
    'Before and after as two previews (before first), with the light figures of each and their change: brightness, clipped black and white, saturation. "Before" is the photo as it came (its framing kept), or the document you pass as before.',
  input_schema: { type: 'object', properties: { before: { type: 'object' } }, additionalProperties: false },
  async run(input, ctx) {
    needCtx(ctx, 'compare', ['pixl', 'photo.info', 'document', 'settings.preview', 'settings.host', 'settings.analyze'])
    const beforeDoc = input.before || original(ctx.document)
    for (const f of [...ENGINE_FIELDS, 'layers']) if (!(f in beforeDoc)) throw new Refusal('InvalidInput', `before/${f}`, 'before must be a whole document')
    if (input.before) {
      const [p] = checkDocument(input.before)
      if (p) throw new Refusal('InvalidInput', `before${p.path === '/' ? '' : p.path}`, p.message)
      holdPaths(hostPaths(ctx.document), input.before, 'before')
    }
    const figures = []
    const previews = []
    for (const doc of [beforeDoc, ctx.document]) {
      const p = await renderPreview(ctx, doc, [lightTap(ctx, 'shown', null)])
      figures.push(lightOf(p.outputs.light.report))
      previews.push({ image: p.image, mime: p.mime })
    }
    const [b, a] = figures
    const change = Object.fromEntries(DELTAS.map((k) => [k, Number((a[k] - b[k]).toFixed(4))]))
    change.clipped_white = Number((Math.max(...a.clipped_white) - Math.max(...b.clipped_white)).toFixed(4))
    change.clipped_black = Number((Math.max(...a.clipped_black) - Math.max(...b.clipped_black)).toFixed(4))
    return ok({
      summary: `Brightness ${b.luma_mean} → ${a.luma_mean}, saturation ${b.mean_saturation} → ${a.mean_saturation}, clipped white ${Math.max(...b.clipped_white)} → ${Math.max(...a.clipped_white)}.`,
      data: { before: b, after: a, change },
      preview: previews,
    })
  },
}

module.exports = { measureMask, compare }
