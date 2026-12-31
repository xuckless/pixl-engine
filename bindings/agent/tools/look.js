'use strict'
// Look: what the photo is, and how the document renders it.

const path = require('node:path')
const { ok, Refusal } = require('./answer')
const { renderDocument, renderPreview, previewOutput, lightTap, framedSize, shownSize, needCtx, modelOf } = require('./common')
const { layerOf } = require('../graph')
const { mimeOf } = require('../engine')
const { planeAreas, PRESENT } = require('../auto')
const { notesFor } = require('../feedback')

/** What an edit does to a photo, cleared: its develop, colour and lens stay. */
const UNEDITED = Object.freeze({ grade: null, layers: [], enhance: null, upscaler: null, retouch: null, output_sharpen: null, overlays: null })

/** The photo as the document develops it, upright and unedited. */
const developed = (ctx) => ({
  ...ctx.document,
  ...UNEDITED,
  framing: { orientation: ctx.settings.framing.orientation, crop: null, outside: null, rotate_degrees: 0, rotate_resampler: ctx.settings.framing.rotate_resampler, transform: null },
})

const round = (v, n = 4) => (typeof v === 'number' ? Number(v.toFixed(n)) : v)

/** The light figures an agent reads: brightness, clipping, colour. */
function lightOf(stats) {
  return {
    space: stats.space,
    luma_mean: round(stats.luma_mean / stats.range_max),
    luma_percentiles: stats.luma_percentiles.map((p) => ({ at: p.percentile, value: round(p.value / stats.range_max) })),
    clipped_black: stats.clipped_low.map((v) => round(v)),
    clipped_white: stats.clipped_high.map((v) => round(v)),
    mean_saturation: round(stats.mean_saturation),
    grey_world_gain: stats.grey_world_gain.map((v) => round(v)),
    noise: stats.noise || null,
  }
}

/** A model ref's name, from its file (`…/pixl_demosaic_v1_bayer.onnx` → `pixl-demosaic-v1-bayer`). */
const modelName = (ref) => path.basename(modelOf(ref.model)).replace(/\.onnx$/, '').replace(/_/g, '-')

/** How a RAW develops: its mode, and in a Scene develop the demosaic and any mosaic denoiser. Null for a photo that is not a RAW. */
function developOf(raw) {
  if (!raw) return null
  if (!raw.Scene) return { mode: typeof raw === 'string' ? raw : Object.keys(raw)[0] }
  const d = raw.Scene.demosaic
  return {
    mode: 'Scene',
    demosaic: d && d.Model ? modelName(d.Model) : String(d).toLowerCase(),
    learned: !!(d && d.Model),
    mosaic_denoise: raw.Scene.mosaic_denoise ? modelName(raw.Scene.mosaic_denoise.model) : null,
  }
}

/** The document in a few lines: its layers, masks, models and geometry. */
function documentSummary(doc) {
  const layers = [...(doc.grade ? doc.grade.layers : []), ...doc.layers.map(layerOf)].map((l) => ({ name: l.name, masked: l.mask !== null, ops: l.stages.flatMap((s) => s.ops.map((o) => Object.keys(o)[0])) }))
  return {
    layers,
    masks: Object.entries(doc.masks).map(([name, r]) => ({ name, status: r.status, area: r.area })),
    develop: developOf(doc.raw),
    enhance: doc.enhance ? doc.enhance.length : 0,
    upscaler: !!(doc.enhance && doc.enhance.some((s) => s.Upscale)),
    retouch_steps: doc.retouch ? doc.retouch.steps.length : 0,
    crop: doc.framing ? doc.framing.crop : null,
    rotate_degrees: doc.framing ? doc.framing.rotate_degrees : 0,
  }
}

const describePhoto = {
  name: 'describe_photo',
  title: 'Describe the photo',
  description:
    'Start here. What the photo is (size, format, colour, HDR, RAW), how its light reads (linear brightness 0–1, the share of clipped black and white per channel, saturation, a grey-world white balance hint), which regions it holds (sky, vegetation, water, hair, face, skin, clothes, the subject, with the share of the frame each covers), the user\'s saved notes for this kind of photo, and what the edit document already holds. No picture: call preview to see it.',
  input_schema: { type: 'object', properties: {}, additionalProperties: false },
  async run(input, ctx) {
    needCtx(ctx, 'describe_photo', ['pixl', 'engine', 'photo.info', 'document', 'settings.analyze', 'settings.framing', 'settings.preview', 'settings.host'])
    const info = ctx.photo.info
    const plain = developed(ctx)
    const { outputs } = await renderDocument(ctx, plain, previewOutput(ctx, plain), { file: false, taps: [lightTap(ctx, 'graded', null)] })
    const signal = ctx.signal || new AbortController().signal
    const areas = await planeAreas(ctx.engine, signal)
    const regions = areas.filter((a) => a.area !== undefined && a.area >= PRESENT).map((a) => ({ label: a.label, area: round(a.area) }))
    const unavailable = areas.filter((a) => a.error !== undefined).map((a) => ({ label: a.label, reason: a.error }))
    const shown = shownSize(info)
    const data = {
      photo: { format: info.format, width: shown.width, height: shown.height, colour: info.color, hdr: info.is_hdr, raw: info.is_raw_mosaic || ctx.photo.input === 'Raw', raw_filter: info.raw_cfa ?? null, gain_map: !!info.gain_map, peak_nits: info.peak_nits ?? null },
      light: lightOf(outputs.light.report),
      regions,
      unavailable,
      notes: ctx.notes && ctx.scope ? notesFor(ctx.notes, ctx.scope) : [],
      document: documentSummary(ctx.document),
    }
    const held = regions.map((r) => r.label).join(', ') || 'no named region'
    return ok({
      summary: `A ${shown.width} × ${shown.height} ${info.format}${info.is_hdr ? ' HDR' : ''} photo holding ${held}.`,
      data,
      next: [
        { tool: 'preview', why: 'see the photo as the document renders it' },
        { tool: 'find', why: 'select a region to edit on its own' },
        { tool: 'list_controls', why: 'see what can be changed' },
      ],
    })
  },
}

const preview = {
  name: 'preview',
  title: 'Preview the edit',
  description:
    'The photo as the edit document renders it now, at the preview size the app set (at most about 1024 px on the long side, metadata stripped). This is what you see by default; for fine detail ask for view_crop. Call it after edits to check them.',
  input_schema: { type: 'object', properties: {}, additionalProperties: false },
  async run(input, ctx) {
    needCtx(ctx, 'preview', ['pixl', 'photo.info', 'document', 'settings.preview', 'settings.host'])
    const p = await renderPreview(ctx, ctx.document)
    return ok({
      summary: `The edit rendered at ${p.size.width} × ${p.size.height}.`,
      data: p.size,
      preview: { image: p.image, mime: p.mime },
      next: [{ tool: 'apply_edits', why: 'change what you see' }, { tool: 'scopes', why: 'read the light as numbers' }],
    })
  },
}

const viewCrop = {
  name: 'view_crop',
  title: 'View a crop at full resolution',
  description:
    'A part of the photo at full resolution, as the edit renders it, to judge focus, noise, edges or a mask up close. rect is [x, y, width, height] as fractions (0–1) of the framed photo. Only when the user has allowed full-resolution views; otherwise it is refused and preview is what you have.',
  input_schema: {
    type: 'object',
    properties: { rect: { type: 'array', items: { type: 'number', minimum: 0, maximum: 1 }, minItems: 4, maxItems: 4 } },
    required: ['rect'],
    additionalProperties: false,
  },
  async run(input, ctx) {
    needCtx(ctx, 'view_crop', ['pixl', 'photo.info', 'document', 'consent', 'settings.crop', 'settings.preview', 'settings.host'])
    if (ctx.consent.full_resolution !== true) {
      throw new Refusal('NoConsent', 'consent.full_resolution', 'the user has not allowed full-resolution views to leave the device; use preview')
    }
    const [x, y, w, h] = input.rect
    if (w <= 0 || h <= 0 || x + w > 1 || y + h > 1) throw new Refusal('InvalidInput', 'rect', 'must be a non-empty rectangle inside the photo', '[x, y, width, height], each 0–1, x + width ≤ 1, y + height ≤ 1')
    const size = framedSize(ctx.photo.info, ctx.document)
    const region = {
      x: Math.floor(x * size.width),
      y: Math.floor(y * size.height),
      width: Math.max(1, Math.round(w * size.width)),
      height: Math.max(1, Math.round(h * size.height)),
      // Each node reads what its own reach needs past the crop.
      margin: 0,
    }
    const c = ctx.settings.crop
    // Not resized, so the preview's resampler is stated only because the field is required.
    const output = { resize: 'None', resampler: ctx.settings.preview.resampler, pixel: c.pixel, encode: c.encode, metadata: c.metadata, dither: c.dither, decode_reduce: null, region }
    const { image } = await renderDocument(ctx, ctx.document, output, { file: true, taps: [] })
    return ok({
      summary: `A ${region.width} × ${region.height} crop at full resolution.`,
      data: { region },
      preview: { image, mime: mimeOf(c.encode) },
    })
  },
}

/** A histogram's counts summed into `n` bins, as shares of the total. */
function bins(counts, n) {
  const total = counts.reduce((a, b) => a + b, 0) || 1
  const out = new Array(n).fill(0)
  counts.forEach((c, i) => {
    out[Math.min(n - 1, Math.floor((i * n) / counts.length))] += c
  })
  return out.map((c) => round(c / total))
}

const scopes = {
  name: 'scopes',
  title: 'Read the light as numbers',
  description:
    'The edited photo\'s scopes as numbers, not pictures: a 32-bin histogram of linear luma (shares, dark to bright), its percentiles, the share of clipped black and white per channel, mean saturation, a 12-bin hue histogram, and the waveform, vectorscope and chromaticity grids the app asks the engine for. Use it to check exposure and clipping after an edit.',
  input_schema: { type: 'object', properties: {}, additionalProperties: false },
  async run(input, ctx) {
    needCtx(ctx, 'scopes', ['pixl', 'photo.info', 'document', 'settings.preview', 'settings.host', 'settings.analyze', 'settings.scopes'])
    // A spec naming no scope is no grids (the engine refuses a spec that asks for none).
    const spec = ctx.settings.scopes && Object.values(ctx.settings.scopes).some((v) => v !== null) ? ctx.settings.scopes : null
    const { outputs } = await renderDocument(ctx, ctx.document, previewOutput(ctx, ctx.document), { file: false, taps: [lightTap(ctx, 'shown', spec)] })
    const stats = outputs.light.report
    const light = lightOf(stats)
    return ok({
      summary: `Mean brightness ${light.luma_mean}; clipped white ${Math.max(...light.clipped_white)}, black ${Math.max(...light.clipped_black)}.`,
      data: {
        ...light,
        luma_histogram: bins(stats.luma_histogram.counts, 32),
        hue_histogram: bins(stats.hue_histogram.map((h) => h.count), 12),
        scopes: stats.scopes || null,
      },
    })
  },
}

module.exports = { describePhoto, preview, viewCrop, scopes, lightOf, UNEDITED }
