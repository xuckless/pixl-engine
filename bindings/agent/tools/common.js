'use strict'
// What the tools share: the host's context, rendering a document, and the
// files a tool writes into the host's `workdir` (named by their content, so
// the same bytes are the same file and nothing depends on call order).
//
// `ctx`, the host's, per call (nothing is kept between calls):
//
//   pixl       require('@xuckless/pixl-engine')
//   engine     engineAdapter(pixl, …) for this photo: the finders, measure,
//              overlay, the subject and depth planes, the level's tilt
//   models     { ref(id, values) → the filled ref (values fill the ref's
//              `$host` keys beside the host's own), entry(id) → the roster
//              entry, has(id) → whether the host gave that model }
//   photo      { source, input, info }: the engine's Source and InputFormat,
//              and probe's SourceInfo
//   document   the edit document (document.js)
//   workdir    a directory the host owns
//   consent    { full_resolution }: whether full-resolution crops may leave
//              the device (decision 45: previews by default)
//   settings   { host: { threads, limits, placement },
//                preview: { longest, resampler, pixel, encode, metadata, dither },
//                crop: { pixel, encode, metadata, dither },
//                framing: { orientation, rotate_resampler, outside },
//                retouch: { space, remove_context },
//                lens: the LensCorrection the host has for this photo (its
//                      lens database's, or dng_lens_correction's), or null,
//                scopes: the ScopeSpec the scopes tool asks for,
//                raw_noise: the MosaicNoise a RAW's mosaic denoiser is told,
//                analyze: the engine's Measure of a working picture (at
//                         'Working', domain 'Linear'),
//                export: { formats: { [name]: Encode }, resampler, pixel,
//                          metadata, dither } }
//   scope, notes  the host's stored feedback (feedback.js), optional
//   gpu, cache the GPU session `placement` { Gpu } runs on, and a render
//              cache, which makes a second look at the photo cheap; optional
//   sessions   the loaded models a render's model steps run on
//              (enhance, the upscaler, a remove step), optional
//   signal     an AbortSignal, optional
//
// Every one of these is the host's: a tool picks none of them.

const { compile } = require('../compile')
const { mimeOf } = require('../engine')
const { renderPhoto, contentFile } = require('../graph')
const { Refusal } = require('./answer')

/** The frame's size as the photo is shown: probe's, its sides swapped by an EXIF turn of 90°. */
function shownSize(info) {
  const turned = info.orientation >= 5 && info.orientation <= 8
  return turned ? { width: info.height, height: info.width } : { width: info.width, height: info.height }
}

/** The enlargement of the document's enhance chain: its Upscale steps' scales multiplied (1 without one). */
const upscaleOf = (document) => (document.enhance || []).reduce((k, step) => (step.Upscale ? k * step.Upscale.scale : k), 1)

/** The framed output's size: the shown frame, enlarged by the chain's upscale, cut by the document's crop. */
function framedSize(info, document) {
  const shown = shownSize(info)
  const k = upscaleOf(document)
  const s = { width: shown.width * k, height: shown.height * k }
  const crop = document.framing && document.framing.crop
  return crop ? { width: Math.round(s.width * crop.width), height: Math.round(s.height * crop.height) } : s
}

/** `document` rendered to `output` with the host's settings (graph.js's renderPhoto). */
function renderDocument(ctx, document, output, asked) {
  const run = { placement: ctx.settings.host.placement, gpu: ctx.gpu ?? null, cache: ctx.cache ?? null, sessions: ctx.sessions, signal: ctx.signal }
  return renderPhoto(ctx.pixl, compile(document, ctx.photo, output, ctx.settings.host), run, asked)
}

/** The measurement of a picture on the way: what the host's `analyze` asks, with `scopes`. */
const lightTap = (ctx, of, scopes) => ({ name: 'light', kind: { Measure: { measure: { ...ctx.settings.analyze, scopes } } }, of })

/** Whether the user let full-resolution views leave the device; a host that says nothing did not. */
const consented = (ctx) => !!ctx.consent && ctx.consent.full_resolution === true

/**
 * The preview's scale. With the user's consent to full-resolution views, the
 * framed picture is fitted to `longest`, never enlarged. Without it, a crop
 * (or a transform that zooms) never raises the sampling density: the scale is
 * the one the uncropped frame gets.
 */
function previewFactor(ctx, document) {
  const free = consented(ctx)
  const size = framedSize(ctx.photo.info, free ? document : { ...document, framing: null })
  const factor = Math.min(1, ctx.settings.preview.longest / Math.max(size.width, size.height))
  const transform = document.framing && document.framing.transform
  const zoom = free || !transform ? 1 : Math.max(1, transform.scale * 2 ** (Math.abs(transform.aspect) / 2))
  return factor / zoom
}

/** The preview's output for `document`. */
function previewOutput(ctx, document) {
  const p = ctx.settings.preview
  const factor = previewFactor(ctx, document)
  return {
    resize: factor < 1 ? { Scale: { factor } } : 'None',
    resampler: p.resampler,
    pixel: p.pixel,
    encode: p.encode,
    metadata: p.metadata,
    dither: p.dither,
    decode_reduce: null,
    region: null,
  }
}

/** `document` rendered at the preview's size: `{ image, mime, size, outputs }`, with `taps`' reports. */
async function renderPreview(ctx, document, taps = []) {
  const { image, size, outputs } = await renderDocument(ctx, document, previewOutput(ctx, document), { file: true, taps })
  return { image, mime: mimeOf(ctx.settings.preview.encode), size, outputs }
}

/** `bytes` written into the workdir under a name from their content; the path. */
const writeFile = (ctx, bytes, ext) => contentFile(ctx.workdir, bytes, ext)

/** The named mask's record, or a refusal naming `field`. */
function maskRecord(document, name, field) {
  const record = Object.hasOwn(document.masks, name) ? document.masks[name] : null
  if (!record) {
    const names = Object.keys(document.masks)
    throw new Refusal('UnknownMask', field, `no mask named "${name}"; find one first`, names.length ? names : null)
  }
  return record
}

/** Throws a TypeError naming the first context key the host left out (a host bug, not a refusal). */
function needCtx(ctx, tool, keys) {
  for (const k of keys) {
    const parts = k.split('.')
    let v = ctx
    for (const p of parts) v = v == null ? undefined : v[p]
    if (v === undefined) throw new TypeError(`${tool}: ctx.${k} is required`)
  }
}

/** Which model a `ModelRef` names: its file's path, or a client's model's id. */
const modelOf = (model) => (model.Client ? model.Client.id : model.Onnx.model_path)

module.exports = { consented, modelOf, shownSize, framedSize, upscaleOf, renderDocument, renderPreview, previewOutput, lightTap, writeFile, maskRecord, needCtx }
