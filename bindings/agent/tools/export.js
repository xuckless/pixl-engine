'use strict'
// Export: a proposal, never a file. The host shows it and asks the user before
// anything is written (decision 45: export, delete and overwrite need the
// user's confirmation).

const { ok, Refusal } = require('./answer')
const { framedSize, needCtx } = require('./common')
const { compile } = require('../compile')
const { check } = require('../schema-check')
const schema = require('../manifest/engine.schema.json')

/** The encoders' quality field, where a format has one (1–100). */
const QUALITY = { Jpeg: 'quality', WebP: 'quality', Avif: 'quality' }

const exportProposal = {
  name: 'export_proposal',
  title: 'Propose an export',
  description:
    'Propose how to export the edited photo: format (one of the app\'s export formats), quality 1–100 where the format has one, longest side in pixels (or none for full size). Nothing is written: the app shows the proposal and the user confirms. Answers the request the app will run once the user agrees.',
  input_schema: {
    type: 'object',
    properties: {
      format: { type: 'string', minLength: 1, maxLength: 20 },
      quality: { type: 'integer', minimum: 1, maximum: 100 },
      longest: { type: 'integer', minimum: 16, maximum: 65535 },
    },
    required: ['format'],
    additionalProperties: false,
  },
  async run(input, ctx) {
    needCtx(ctx, 'export_proposal', ['photo', 'document', 'settings.export', 'settings.host'])
    const e = ctx.settings.export
    const template = Object.hasOwn(e.formats, input.format) ? e.formats[input.format] : null
    if (!template) throw new Refusal('InvalidInput', 'format', `the app offers no export format "${input.format}"`, Object.keys(e.formats))
    const encode = JSON.parse(JSON.stringify(template))
    const variant = Object.keys(encode)[0]
    if (input.quality !== undefined) {
      const field = QUALITY[variant]
      if (!field) throw new Refusal('InvalidInput', 'quality', `${input.format} has no quality to set`)
      encode[variant][field] = input.quality
    }
    let resize = 'None'
    if (input.longest !== undefined) {
      const size = framedSize(ctx.photo.info, ctx.document)
      const factor = input.longest / Math.max(size.width, size.height)
      if (factor < 1) resize = { Scale: { factor } }
    }
    const output = { resize, resampler: e.resampler, pixel: e.pixel, encode, metadata: e.metadata, dither: e.dither, decode_reduce: null, region: null }
    const problems = check({ $ref: '#/$defs/Encode' }, encode, schema, '')
    if (problems.length) throw new Refusal('InvalidInput', 'quality', `${problems[0].path} ${problems[0].message}`)
    const request = compile(ctx.document, ctx.photo, output, ctx.settings.host)
    return ok({
      summary: `Export as ${input.format}${input.quality !== undefined ? ` at quality ${input.quality}` : ''}${resize === 'None' ? ' at full size' : `, ${input.longest} px on the long side`}; the user confirms before anything is written.`,
      data: { needs_confirmation: true, format: input.format, request },
    })
  },
}

module.exports = { exportProposal }
