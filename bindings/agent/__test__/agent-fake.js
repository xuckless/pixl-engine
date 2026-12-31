'use strict'
// The agent path's fakes: a binding whose convert and analyze answer as the
// test says and record every request, the roster's refs filled as a host
// fills them, and a whole host context (tools/common.js) around them.

const fs = require('node:fs')
const os = require('node:os')
const path = require('node:path')
const { fakeEngine } = require('./fake')
const { newDocument } = require('../document')
const { LOOK } = require('../controls')
const roster = require('../../models/roster.json')

const stats = (over = {}) => ({
  space: 'Srgb',
  range_max: 255,
  luma_mean: 102,
  luma_percentiles: [{ percentile: 0.01, value: 5 }, { percentile: 0.5, value: 100 }, { percentile: 0.99, value: 250 }],
  clipped_low: [0.001, 0.001, 0.002],
  clipped_high: [0.03, 0.02, 0.01],
  mean_saturation: 0.31,
  grey_world_gain: [1.02, 1, 0.97],
  noise: null,
  luma_histogram: { counts: Array.from({ length: 256 }, (_, i) => (i < 128 ? 2 : 1)) },
  hue_histogram: Array.from({ length: 36 }, (_, i) => ({ hue_start: i * 10, hue_end: i * 10 + 10, count: i, mean_saturation: 0.3 })),
  scopes: null,
  ...over,
})

/**
 * A binding: a request lowers to a graph of one source and one sink, edits are
 * kept with it, and a render answers bytes that name what it drew and the
 * stats given. `renders` holds each one's request, layers and measurements.
 */
function fakePixl({ convertError = null, analyzed = [stats()] } = {}) {
  const renders = []
  let n = 0
  const source = { uid: 's', name: 'source', kind: { DecodeFile: {} }, curves: [], inputs: [] }
  const sink = { uid: 'f', name: 'file', kind: { EncodeFile: {} }, curves: [], inputs: [{ port: 'image', from: 's' }] }
  return {
    renders,
    async graphFromConvert({ request }) {
      if (convertError) throw convertError
      const { region } = request
      const roi = region && { x: region.x, y: region.y, width: region.width, height: region.height }
      return { report: { outputs: ['file'], roi, graded: 's' }, objects: { graph: { request, edits: [] } } }
    },
    async graphJson() {
      return { report: { nodes: [source, sink], outputs: [{ name: 'file', from: 'f' }] }, objects: {} }
    },
    async applyEdits({ edits }, { graph }) {
      return { report: { undo: [] }, objects: { graph: { ...graph, edits } } }
    },
    async extent(_, { graph }) {
      const scale = graph.request.resize.Scale ? graph.request.resize.Scale.factor : 1
      return { report: { x: 0, y: 0, width: Math.round(4000 * scale), height: Math.round(3000 * scale) }, objects: {} }
    },
    async render(request, { graph }) {
      const added = graph.edits.filter((e) => e.AddNode).map((e) => e.AddNode.node)
      const layers = added.filter((x) => x.kind.Adjustment)
      const measures = added.filter((x) => x.kind.Measure).map((x) => x.kind.Measure.measure)
      renders.push({ convert: graph.request, layers, measures, edits: graph.edits, request })
      const { grade, framing, region } = graph.request
      return {
        report: {
          outputs: {
            file: { type: 'Encoded', bytes: 'outputs/file/bytes' },
            ...(measures.length ? { light: { type: 'Measurement', report: analyzed[Math.min(n++, analyzed.length - 1)] } } : {}),
          },
        },
        objects: { 'outputs/file/bytes': Buffer.from(`render ${JSON.stringify([grade, layers, framing, region])}`) },
      }
    },
  }
}

/** A PixlError as the binding throws it. */
function pixlError(code, field, message) {
  const e = new Error(message)
  e.name = 'PixlError'
  e.code = code
  e.detail = { [code]: field ? { field, reason: message } : { reason: message } }
  return e
}

const HOST = {
  runtime_library: '/ort/libonnxruntime.so',
  provider: 'Cpu',
  session: { threads: 4, optimisation: 'All', deterministic: true, intra_op_spinning: false, cpu_arena: true, dimensions: [] },
}

/** The roster's refs filled as `@xuckless/pixl-models`' `ref` does, for the ids given. */
function fakeModels(ids) {
  const entry = (id) => roster.models.find((m) => m.id === id)
  const fill = (id, v, values) => {
    if (Array.isArray(v)) return v.map((x) => fill(id, x, values))
    if (v && typeof v === 'object') {
      const keys = Object.keys(v)
      if (keys.length === 1 && keys[0] === '$file') return `/models/${id}/${v.$file}`
      if (keys.length === 1 && keys[0] === '$host') {
        const all = { ...HOST, ...values }
        if (all[v.$host] === undefined) throw new Error(`${id} needs host.${v.$host}`)
        return all[v.$host]
      }
      return Object.fromEntries(keys.map((k) => [k, fill(id, v[k], values)]))
    }
    return v
  }
  return {
    has: (id) => ids.includes(id),
    entry: (id) => entry(id),
    ref: (id, values) => fill(id, entry(id).ref, values),
  }
}

const PIXEL = { depth: 'Eight', channels: null }
const PNG = { Png: { compression: 'Fast', filter: 'NoFilter' } }
const STRIP = { exif: false, icc: true, xmp: false, iptc: false }

const SETTINGS = Object.freeze({
  host: { threads: 4, limits: null, placement: 'Cpu' },
  preview: { longest: 1024, resampler: 'Lanczos3', pixel: PIXEL, encode: PNG, metadata: STRIP, dither: 'None' },
  crop: { pixel: PIXEL, encode: PNG, metadata: STRIP, dither: 'None' },
  framing: { orientation: 'Normal', rotate_resampler: 'Lanczos3', outside: 'Crop' },
  retouch: { space: LOOK, remove_context: 1 },
  raw_noise: 'MeasuredGreenFloor',
  analyze: { at: 'Working', domain: 'Linear', bins: 256, percentiles: [0.01, 0.5, 0.99], clip_low: 0, clip_high: 1, hue_bins: 36, stride: 1, transparent: 'Exclude', noise: false, scopes: null },
  export: {
    formats: { JPEG: { Jpeg: { quality: 85, subsampling: 'Half', optimize: false, gain_map: null } }, PNG },
    resampler: 'Lanczos3',
    pixel: PIXEL,
    metadata: { exif: true, icc: true, xmp: true, iptc: true },
    dither: 'None',
  },
})

const INFO = { format: 'jpeg', width: 4000, height: 3000, orientation: 1, color: 'sRGB IEC61966-2.1', is_hdr: false, is_raw_mosaic: false, gain_map: null, peak_nits: null }

/** A host context for one photo. `engine` is fake.js's adapter. */
function toolCtx(over = {}) {
  const workdir = fs.mkdtempSync(path.join(os.tmpdir(), 'pixl-agent-'))
  return {
    pixl: fakePixl(),
    engine: fakeEngine(),
    models: fakeModels(['pixl-enhance-v1', 'nafnet-sidd-w32', 'migan-512', 'realesr-general-x4v3', 'span-x4-ch48', 'sam3', 'dinov2-s-ade', 'u2netp', 'sam2-1-hiera-tiny']),
    photo: { source: { Path: '/photos/beach.jpg' }, input: 'Jpeg', info: INFO },
    document: newDocument({ color: 'Preserve' }),
    workdir,
    consent: { full_resolution: false },
    settings: SETTINGS,
    ...over,
  }
}

module.exports = { fakePixl, pixlError, fakeModels, toolCtx, stats, SETTINGS, INFO }
