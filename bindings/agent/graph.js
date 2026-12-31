'use strict'
// A photo as the engine's graph. The engine lowers its `ConvertRequest` (the
// develop, the host's own grade, the framing, the file); the agent's layers are
// nodes of their own, each under a permanent UID, put in after the grade by
// edits. Measurements and models read a node of the same graph.

const crypto = require('node:crypto')
const fs = require('node:fs')
const path = require('node:path')

/** The UID of the agent's node `name`: the same name is always the same node. */
const uidOf = (name) => crypto.createHash('sha256').update(`pixl-agent/${name}`).digest('hex').slice(0, 32)
/** What the photo's own nodes are named under, so they too keep their UIDs from render to render. */
const NAMESPACE = uidOf('photo')

const FILE = 'file'
const NOW = Object.freeze({ ticks: 0, timescale: 1 })

const node = (name, kind, inputs) => ({ uid: uidOf(name), name, kind, curves: [], inputs })

/** The node of the grade layer `layer` (the engine's `GradeLayer`), named and addressed by the layer's name. */
const layerNode = (layer) => node(layer.name, { Adjustment: { layer, opacity: 1, blend: { mode: 'Normal', space: 'LinearWorking' } } }, [])

/** The `GradeLayer` a layer's node holds. */
const layerOf = (n) => n.kind.Adjustment.layer

/** The leaves that differ between two JSON values, as `[pointer, value]`; a list of another length is one leaf. */
function leaves(before, after, at) {
  if (JSON.stringify(before) === JSON.stringify(after)) return []
  const kind = (v) => (Array.isArray(v) ? `list ${v.length}` : v && typeof v === 'object' ? `object ${Object.keys(v).join()}` : 'leaf')
  if (kind(before) !== kind(after) || kind(after) === 'leaf') return [[at, after]]
  return Object.keys(after).flatMap((k) => leaves(before[k], after[k], `${at}/${k}`))
}

/**
 * The engine's `Edit`s, by UID, that make the layer nodes `before` into
 * `after`: a `SetParam` for each value that changed, `RemoveNode` and
 * `AddNode` for a layer that went or came (`index` counts the layers).
 */
function layerEdits(before, after) {
  const held = new Map(before.map((n) => [n.uid, n]))
  const kept = new Set(after.map((n) => n.uid))
  return [
    ...before.filter((n) => !kept.has(n.uid)).map((n) => ({ RemoveNode: { uid: n.uid } })),
    ...after.flatMap((n, index) => {
      const was = held.get(n.uid)
      if (!was) return [{ AddNode: { node: n, index } }]
      return leaves(was.kind.Adjustment, n.kind.Adjustment, '').map(([path, value]) => ({ SetParam: { uid: n.uid, path, value } }))
    }),
  ]
}

/** What an edit touched, named as the engine names a node's field. */
function touched(edit) {
  const [[kind, e]] = Object.entries(edit)
  return `nodes[${kind === 'AddNode' ? e.node.uid : e.uid}]${e.path ?? ''}`
}

/** The edits that put `layers` after the node `graded` of `graph`, and the node the picture then comes from. */
function wired(graph, graded, layers) {
  let from = graded
  const edits = layers.map((n, i) => {
    const edit = { AddNode: { node: { ...n, inputs: [{ port: 'backdrop', from }] }, index: graph.nodes.length + i } }
    from = n.uid
    return edit
  })
  if (layers.length) {
    for (const n of graph.nodes) {
      const ports = new Set(n.inputs.filter((i) => i.from === graded).map((i) => i.port))
      for (const port of ports) edits.push({ Connect: { uid: n.uid, port, from } })
    }
    for (const o of graph.outputs) if (o.from === graded) edits.push({ SetOutput: { name: o.name, from } })
  }
  return { edits, graded: from }
}

/** `placement` as the call takes it: the nodes of the kinds the host keeps on the CPU, by UID. */
function placed(placement, graph) {
  if (placement === 'Cpu') return 'Cpu'
  const kinds = new Set(placement.Gpu.cpu_kinds)
  return { PerNode: { cpu_nodes: graph.nodes.filter((n) => kinds.has(Object.keys(n.kind)[0])).map((n) => n.uid) } }
}

/** `bytes` written into `dir` under a name from their content, so two writers never take each other's file; the path. */
function contentFile(dir, bytes, ext) {
  const name = `pixl-agent-${crypto.createHash('sha256').update(bytes).digest('hex').slice(0, 24)}.${ext}`
  const file = path.join(dir, name)
  if (!fs.existsSync(file)) fs.writeFileSync(file, bytes)
  return file
}

/** Loaded models as the binding takes them. */
const modelObjects = (sessions) => Object.fromEntries((sessions || []).map((m, i) => [`models/${i}`, m]))

/**
 * Render a photo.
 *
 * - `photo`: `{ convert, layers }` (compile.js): a `ConvertRequest` and the
 *   agent's layer nodes. The request's `threads` and `limits` are the render's.
 * - `run`: `{ placement, gpu, cache, sessions, signal }`, the host's.
 *   `placement` is 'Cpu' or `{ Gpu: { cpu_kinds } }` on `gpu`: the engine
 *   refuses a kind with no kernel, so the host names those it wants on the CPU.
 * - `file`: whether the encoded file is made.
 * - `taps`: `{ name, kind, of }`, nodes that read a picture on the way: `of`
 *   'graded' (after the grade and the layers, at the photo's own size) or
 *   'shown' (what the file is written from).
 *
 * Resolves `{ outputs, objects, size, image }`: the render's reports by name,
 * the objects they mention, the shown picture's size, and the file's bytes.
 */
async function renderPhoto(pixl, photo, run, { file, taps }) {
  const { convert } = photo
  const options = run.signal ? { signal: run.signal } : {}
  const models = modelObjects(run.sessions)
  const lowered = await pixl.graphFromConvert({ request: convert, namespace: NAMESPACE }, models)
  const { graph: base, ...resources } = lowered.objects
  const shape = (await pixl.graphJson({}, { graph: base })).report
  const { edits, graded } = wired(shape, lowered.report.graded, photo.layers)
  const sink = shape.nodes.find((n) => n.uid === shape.outputs.find((o) => o.name === FILE).from)
  const read = sink.inputs.find((i) => i.port === 'image' || i.port === 'base').from
  const shown = read === lowered.report.graded ? graded : read
  const at = { graded, shown }
  taps.forEach((t, i) => {
    const n = node(`tap/${t.name}`, t.kind, [{ port: 'image', from: at[t.of] }])
    edits.push({ AddNode: { node: n, index: shape.nodes.length + photo.layers.length + i } }, { SetOutput: { name: t.name, from: n.uid } })
  })
  const { graph } = (await pixl.applyEdits({ edits }, { graph: base })).objects
  const { report: extent } = await pixl.extent({ node: shown, at: NOW }, { graph, ...resources, ...models })
  const { report, objects } = await pixl.render(
    {
      outputs: [...(file ? [FILE] : []), ...taps.map((t) => t.name)],
      keep: [],
      at: NOW,
      span: 'Instant',
      roi: lowered.report.roi,
      scale: { num: 1, den: 1 },
      placement: placed(run.placement, shape),
      threads: { Scoped: convert.threads },
      limits: convert.limits,
    },
    { graph, ...resources, ...models, gpu: run.placement === 'Cpu' ? null : run.gpu, cache: run.cache },
    options,
  )
  const size = lowered.report.roi || extent
  return {
    outputs: report.outputs,
    objects,
    size: { width: size.width, height: size.height },
    image: file ? objects[report.outputs[FILE].bytes] : null,
  }
}

/** One analysis (the engine's `ImageAnalysisKind`) of `frame`'s graded picture: its report, and its objects by their last names. */
async function analyse(pixl, frame, analysis, run) {
  const { outputs, objects } = await renderPhoto(pixl, { convert: frame, layers: [] }, run, {
    file: false,
    taps: [{ name: 'analysis', kind: { ImageAnalysis: { analysis } }, of: 'graded' }],
  })
  const prefix = 'outputs/analysis/'
  const held = Object.fromEntries(Object.entries(objects).filter(([k]) => k.startsWith(prefix)).map(([k, v]) => [k.slice(prefix.length), v]))
  return { report: outputs.analysis.report, objects: held }
}

/**
 * The embedding of `frame` a prompt or phrase segmenter reads, for
 * `engineAdapter`'s `embeddings`: the host makes it once a photo and keeps it
 * (`embeddingBytes` stores it). `encoder` is the ref's own.
 */
async function photoEmbedding(pixl, frame, { encoder, guide }, run) {
  const { objects } = await analyse(pixl, frame, { PromptEmbedding: { encoder, guide } }, run)
  return objects.embedding
}

module.exports = { contentFile, uidOf, placed, node, layerNode, layerOf, layerEdits, touched, renderPhoto, analyse, photoEmbedding, modelObjects, NOW }
