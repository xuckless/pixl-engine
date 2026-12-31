'use strict'
// The engine adapter: the only place pixl-agent's finders call `@xuckless/pixl-engine`. The
// orchestrator talks to this interface, so its tests run on a fake (and a host
// may wrap or replace it):
//
//   preview()                          → { image, mime }      the photo, small, for an overlay
//   find({ finder, prompt, box, points, threshold, signal })
//                                      → { mask, confidence, bounds, model }
//   measure({ png, threshold, compare, depth })
//                                      → measure_mask's report
//   overlay({ mask })                  → { image, mime }      the mask tinted over the preview
//   subject(signal), depth(signal)     → { png, threshold } | null   for the cascade's checks 4 and 5
//   tilt()                             → the Level transform `suggest_upright` measured, or null
//
// One adapter serves one photo: it keeps the runs it made (a segmenter's planes,
// the depth plane) for that photo only, and nothing past it.
//
// Every option is the host's and none has a default: a missing one is a
// TypeError naming it, as the engine refuses by field.

const { finder: finderById, DEPTH, FACE_PARTS } = require('./workers')
const { planeMask, polygonMask } = require('./scene')
const { analyse, contentFile, layerNode, modelObjects, node, renderPhoto, NOW } = require('./graph')

const REQUIRED = ['frame', 'preview', 'run', 'planes', 'refs', 'sessions', 'embeddings', 'prompt', 'concept', 'measure', 'overlay', 'upright', 'workdir']

function need(options, key) {
  if (!(key in options) || options[key] === undefined) throw new TypeError(`engineAdapter: options.${key} is required`)
  return options[key]
}

function mimeOf(encode) {
  if (encode && typeof encode === 'object') {
    if ('Png' in encode) return 'image/png'
    if ('Jpeg' in encode) return 'image/jpeg'
    if ('WebP' in encode) return 'image/webp'
  }
  throw new TypeError("engineAdapter: options.preview.encode must be { Png }, { Jpeg } or { WebP } (what a vision model reads)")
}

/** A `Mask` (the engine's) selecting `mask`: a plane written to a file, or polygons. */
function maskJson(mask, rasterRef, resampler) {
  const component = (shape) => ({ shape, mode: 'Add', opacity: 1, invert: false, feather: { radius: 0, edge: 'Extend' }, refine: null, smooth: 0, contrast: 0, shift: 0 })
  if (mask.kind === 'plane') return { components: [component({ Raster: { source: rasterRef(mask), resampler } })], edge: null, invert: false, space: null }
  return { components: mask.polygons.map((p) => component({ Polygon: p })), edge: null, invert: false, space: null }
}

/**
 * The adapter over the real binding.
 *
 * - `pixl`: `require('@xuckless/pixl-engine')`.
 * - `frame`: a `ConvertRequest` whose picture every finder reads: the photo
 *   developed, oriented and through its lens, SDR, with `grade`, `framing`
 *   past the orientation, and every look field null. Its file is never made.
 * - `preview`: a `ConvertRequest` for the overlay's view (512–768 px,
 *   `grade: null`); the overlay is the same request with one layer.
 * - `run`: `{ placement, gpu, cache }` for every render (graph.js); a
 *   `cache` keeps the frame between finders, null makes it each time.
 * - `planes`: `{ upsample, png, bounds_at, plane_longest }` for every finder's planes;
 *   `plane_longest` is at most the frame's longer side (the engine refuses more), or null.
 * - `refs`: roster id → the filled ref (`models.ref(id, host)`); `sessions`: roster
 *   id → the loaded `ModelSession`s of the models the adapter runs for it. The
 *   engine leaves a session that serves none of a graph's models unused, so
 *   for a prompt or concept segmenter pass its decoder's (and SAM 3's text
 *   encoder's), not its image encoder's: the encoder's session belongs to
 *   the host's own `photoEmbedding`. `embeddings`: roster id → the frame's
 *   `PromptEmbedding` (SAM 2.1's, SAM 3's), or `{}`.
 * - `prompt`: `{ candidates, activation }` for `segmentPrompt`; `concept`:
 *   `{ max_instances, activation }` for `segmentConcept`.
 * - `measure`: `{ boundary_tolerance, edge_percentile, edge_tolerance, threads }`.
 * - `overlay`: `{ color: { r, g, b }, opacity }`, the tint a mask is shown in.
 * - `upright`: `{ mode: 'Level', focal }`, or null (no level proposed).
 * - `workdir`: a directory the host owns, where planes are written for the
 *   engine to read as `{ Png: path }` (in a request, bytes are a list of numbers).
 */
function engineAdapter(pixl, options) {
  for (const key of REQUIRED) need(options, key)
  const { frame, preview, run, planes, refs, sessions, embeddings, prompt, concept, measure, overlay, upright, workdir } = options
  const mime = mimeOf(preview.encode)
  const runs = new Map() // model id → Promise<{ report, objects }>
  const files = new WeakMap() // a plane's bytes → the file they were written to

  const ref = (id) => {
    if (!refs[id]) {
      const e = new Error(`no ref for ${id}: the host has not given this model`)
      e.code = 'MissingModel'
      throw e
    }
    return refs[id]
  }
  const sessionsOf = (...ids) => ids.flatMap((id) => sessions[id] || [])
  const rasterRef = (mask) => {
    if (!files.has(mask.png)) files.set(mask.png, contentFile(workdir, mask.png, 'png'))
    mask.file = files.get(mask.png)
    return { Png: mask.file }
  }

  /** One analysis of the frame, on the models `ids` name. */
  const analysisOf = (analysis, ids, signal) => analyse(pixl, frame, analysis, { ...run, sessions: sessionsOf(...ids), signal })

  /** `model`'s planes, each with its PNG; made once a photo. A run that failed or was stopped is not kept. */
  function segmentRun(model, signal) {
    if (!runs.has(model)) {
      const segment = { region: null, segmenter: { Classes: ref(model) }, refine: null, ...planes }
      const made = analysisOf({ Segment: segment }, [model], signal).then(({ report, objects }) => ({
        ...report,
        planes: report.planes.map((p, i) => ({ ...p, png: objects[`planes/${i}/png`] })),
      }))
      runs.set(model, made)
      made.catch(() => runs.delete(model))
    }
    return runs.get(model)
  }

  async function certainty(png, threshold) {
    // A plane's pixels at >= 0.9 over its pixels at >= the threshold.
    const r = await measureMask({ png, threshold, compare: [{ png, threshold: 0.9 }], depth: null })
    return r.compare[0].iou
  }

  /** The `MaskMeasure` of a plane on its own size; the others are brought to it. */
  async function measureMask({ png, threshold, compare, depth }) {
    const rect = { x: 0, y: 0, width: png.readUInt32BE(16), height: png.readUInt32BE(20) }
    const canvas = node('measure/frame', { Solid: { rect, rgb: [0, 0, 0], alpha: 1, colour: { headroom_nits: null, referred: 'Display', unbounded: false } } }, [])
    const nodes = [canvas]
    const plane = (name, bytes, port) => {
      const n = node(`measure/${name}`, { MaskRaster: { raster: { source: rasterRef({ png: bytes }), resampler: 'Nearest' } } }, [{ port: 'frame', from: canvas.uid }])
      nodes.push(n)
      return { port, from: n.uid }
    }
    const inputs = [plane('mask', png, 'mask'), ...compare.map((c, i) => plane(`compare/${i}`, c.png, 'compare')), ...(depth ? [plane('depth', depth.png, 'depth')] : [])]
    const measured = node('measure', {
      MaskMeasure: {
        threshold,
        compare: compare.map((c) => c.threshold),
        boundary_tolerance: measure.boundary_tolerance,
        depth: depth ? { edge_percentile: measure.edge_percentile, edge_tolerance: measure.edge_tolerance } : null,
      },
    }, inputs)
    const { graph } = (await pixl.graph({ graph: { nodes: [...nodes, measured], outputs: [{ name: 'measure', from: measured.uid }] } })).objects
    const { report } = await pixl.render(
      { outputs: ['measure'], keep: [], at: NOW, span: 'Instant', roi: null, scale: { num: 1, den: 1 }, placement: 'Cpu', threads: { Scoped: measure.threads }, limits: frame.limits },
      { graph },
    )
    return report.outputs.measure.report
  }

  const normalised = (b, w, h) => (b ? [b.x / w, b.y / h, b.width / w, b.height / h] : null)

  async function find({ finder, prompt: text, box, points, threshold, signal }) {
    const f = finderById(finder)
    if (!f) throw new TypeError(`find: no finder ${finder}`)
    if (f.call === 'segment') {
      const report = await segmentRun(f.model, signal)
      const plane = report.planes.find((p) => p.name === f.plane)
      if (!plane) throw new Error(`${f.model} gave no plane named ${f.plane}`)
      const value = await certainty(plane.png, threshold)
      return {
        mask: planeMask(plane.png),
        confidence: value === null ? null : { value, measure: 'certainty' },
        bounds: normalised(plane.bounds, report.frame_width, report.frame_height),
        model: f.model,
      }
    }
    if (f.call === 'segment_prompt') {
      const r = ref(f.model)
      const { report, objects } = await pixl.segmentPrompt(
        {
          decoder: r.decoder,
          prompt: {
            rect: box ? { x: box[0], y: box[1], width: box[2], height: box[3] } : null,
            points: (points || []).map(([x, y]) => ({ at: { x, y }, label: 'Foreground' })),
          },
          candidates: prompt.candidates,
          activation: prompt.activation,
          ...planes,
          threads: frame.threads,
        },
        { embedding: embeddings[f.model], ...modelObjects(sessionsOf(f.model)) },
        { signal },
      )
      const plane = report.planes[0]
      if (!plane) throw new Error(`${f.model} gave no candidate`)
      return {
        mask: planeMask(objects['planes/0/png']),
        confidence: { value: plane.predicted_iou, measure: 'predicted_iou' },
        bounds: normalised(plane.bounds, report.frame_width, report.frame_height),
        model: f.model,
      }
    }
    if (f.call === 'segment_concept') {
      // The first phrase model the host gave (FINDERS: SAM 3, then EfficientSAM3).
      const model = f.models.find((m) => refs[m])
      if (!model) {
        const e = new Error(`no ref for ${f.models.join(' or ')}: the host has not given a phrase model`)
        e.code = 'MissingModel'
        throw e
      }
      const r = ref(model)
      const { report, objects } = await pixl.segmentConcept(
        {
          text_encoder: r.text_encoder,
          decoder: r.decoder,
          prompt: { text, exemplars: [] },
          min_score: threshold,
          max_instances: concept.max_instances,
          activation: concept.activation,
          ...planes,
          threads: frame.threads,
        },
        { embedding: embeddings[model], ...modelObjects(sessionsOf(model)) },
        { signal },
      )
      // The best instance: the engine sorts them best first.
      const best = report.instances[0]
      if (!best) throw new Error(`${model} found no "${text}" above ${threshold}`)
      return {
        mask: planeMask(objects['instances/0/png']),
        confidence: { value: best.score, measure: 'score' },
        bounds: [best.rect.x, best.rect.y, best.rect.width, best.rect.height],
        model,
      }
    }
    if (f.call === 'faces') {
      const { report } = await analysisOf({ Faces: { region: null, detector: ref(f.detector), landmarks: ref(f.model) } }, [f.detector, f.model], signal)
      if (!report.faces.length) throw new Error('no face found')
      const parts = FACE_PARTS[text]
      const polygons = report.faces.flatMap((face) => parts.map((p) => face.outlines[p]))
      const score = Math.min(...report.faces.map((face) => face.score))
      return { mask: polygonMask(polygons), confidence: { value: score, measure: 'score' }, bounds: null, model: f.model }
    }
    throw new TypeError(`find: ${f.call} is not a finder call`)
  }

  /** The preview with `layers` on it. */
  async function shown(layers) {
    const { image } = await renderPhoto(pixl, { convert: preview, layers }, run, { file: true, taps: [] })
    return { image, mime }
  }

  return {
    preview: () => shown([]),
    find,
    measure: measureMask,
    async overlay({ mask }) {
      const layer = {
        name: 'pixl-auto overlay',
        enabled: true,
        opacity: overlay.opacity,
        mask: maskJson(mask, rasterRef, 'Nearest'),
        blend: { mode: 'Normal', space: 'LinearWorking' },
        stages: [{ space: 'LinearWorking', ops: [{ Fill: { color: overlay.color, space: 'Srgb' } }] }],
      }
      return shown([layerNode(layer)])
    },
    async subject(signal) {
      if (!refs.u2netp) return null
      const report = await segmentRun('u2netp', signal)
      const plane = report.planes.find((p) => p.name === 'subject')
      return plane ? { png: plane.png, threshold: 0.5 } : null
    },
    async depth(signal) {
      if (!refs[DEPTH.model]) return null
      const report = await segmentRun(DEPTH.model, signal)
      const plane = report.planes.find((p) => p.name === DEPTH.plane)
      return plane ? { png: plane.png } : null
    },
    async tilt() {
      if (!upright) return null
      const { report } = await analysisOf({ Upright: upright }, [])
      return report.horizontal.length || report.vertical.length ? report.transform : null
    },
    rasterRef,
  }
}

module.exports = { engineAdapter, maskJson, mimeOf }
