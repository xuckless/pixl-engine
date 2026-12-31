'use strict'
// A project: any graph of the engine (a document, a comp, a timeline, a
// scene, a sound), as JSON beside the objects its nodes read. Pure functions
// over the binding: nothing is kept, and a project given is never changed.
//
//   project   { graph: the engine's Graph as JSON,
//               resources: { 'stills/…' | 'fonts/…' | …: the object } }

const schema = require('./manifest/engine.schema.json')
const { check } = require('./schema-check')
const { uidOf, placed, modelObjects } = require('./graph')
const { Refusal } = require('./tools/answer')

const kindOf = (node) => Object.keys(node.kind)[0]
const nodeOf = (graph, uid) => graph.nodes.find((n) => n.uid === uid) || null

/** `options` of a binding call: the host's signal, when it gave one. */
const cancelled = (signal) => (signal ? { signal } : {})

const load = async (pixl, graph) => (await pixl.graph({ graph })).objects.graph

/** A node's ports and what it makes, as the engine states them for its payload. */
const signature = async (pixl, node) => (await pixl.nodePorts({ kind: node.kind })).report

/** The strings in a payload that name a file, a library or a model on the host's machine. */
function hostPaths(value, found = new Set()) {
  if (Array.isArray(value)) value.forEach((v) => hostPaths(v, found))
  else if (value && typeof value === 'object') {
    for (const [key, v] of Object.entries(value)) {
      // A curve's `path` points into its own node.
      if (key === 'curves') continue
      // `Png`, `Tiff`, `Jxl`: a `RasterRef`'s file; the same words name encoders, whose values are objects.
      if (typeof v === 'string' && /^(Path|path|Png|Tiff|Jxl|dir|.*_(path|library|dir|directory))$/.test(key)) found.add(v)
      else hostPaths(v, found)
    }
  }
  return found
}

/**
 * Refuses, by `field`, a file, library or model that `value` names and `given`
 * (a `hostPaths` set) does not hold: an agent works on what the host put
 * there, and never makes the engine open anything else.
 */
function holdPaths(given, value, field) {
  for (const path of hostPaths(value)) {
    if (!given.has(path)) throw new Refusal('NoConsent', field, 'names a file or a model the app did not give; in a project, use import_file or a key it has')
  }
}

const heldBy = (graph) => hostPaths(graph.nodes.map((n) => n.kind))

/** Every problem with `edits` against the engine's types; the first is refused by its place. */
function checkEdits(edits) {
  edits.forEach((edit, i) => {
    const [p] = check({ $ref: '#/$defs/Edit' }, edit, schema)
    if (p) throw new Refusal('InvalidInput', `edits/${i}${p.path === '/' ? '' : p.path}`, p.message)
  })
}

/** `edits` applied, whatever they name: the new project and the edits that undo them. */
async function edited(pixl, project, edits) {
  checkEdits(edits)
  const { report, objects } = await pixl.applyEdits({ edits }, { graph: await load(pixl, project.graph) })
  const graph = (await pixl.graphJson({}, { graph: objects.graph })).report
  return { project: { ...project, graph }, undo: report.undo }
}

/** An agent's `edits` applied: none may name a file or a model `project` does not hold. */
async function applyToProject(pixl, project, edits) {
  const done = await edited(pixl, project, edits)
  const given = heldBy(project.graph)
  for (const n of done.project.graph.nodes) holdPaths(given, n.kind, `nodes[${n.uid}].kind`)
  return done
}

/**
 * The host's way back: the `undo` an answer gave, applied. It may name a file
 * the project no longer holds (it undoes a removal), so nothing is refused for
 * it: the list is the host's, never the agent's.
 */
const undoInProject = (pixl, project, undo) => edited(pixl, project, undo)

/** What is wrong with the wiring of the nodes `uids`: a port they do not have, one left open, a value of another type. */
async function wiring(pixl, graph, uids) {
  const said = []
  for (const uid of uids) {
    const node = nodeOf(graph, uid)
    if (!node || node.kind.Plugin) continue
    const { ports } = await signature(pixl, node)
    const at = `${kindOf(node)} ${uid}`
    for (const { port, from } of node.inputs) {
      const wanted = ports.find((p) => p.name === port)
      const source = nodeOf(graph, from)
      if (!wanted) said.push(`${at} has no port "${port}"; its ports are ${ports.map((p) => p.name).join(', ') || 'none'}`)
      else if (!source) said.push(`${at}: port "${port}" reads ${from}, which is no node`)
      else if (!source.kind.Plugin) {
        const { output } = await signature(pixl, source)
        if (output !== wanted.type) said.push(`${at}: port "${port}" takes ${wanted.type}, and ${kindOf(source)} makes ${output}`)
      }
    }
    for (const p of ports) if (p.arity === 'Required' && !node.inputs.some((i) => i.port === p.name)) said.push(`${at}: port "${p.name}" (${p.type}) is open`)
  }
  return said
}

/**
 * `project` with the graphs of `parts` (`{ outputs: name → name, graph }`)
 * and `resources` beside what it holds. A name or a key already taken is
 * refused by `field`.
 */
async function joined(pixl, project, parts, resources, field) {
  const taken = Object.keys(resources).find((k) => k in project.resources)
  if (taken) throw new Refusal('InvalidInput', field, `the project already holds ${taken}; give another name`)
  const names = new Set(project.graph.outputs.map((o) => o.name))
  let count = project.graph.nodes.length
  const edits = []
  for (const { graph, rename } of parts) {
    for (const node of graph.nodes) edits.push({ AddNode: { node, index: count++ } })
    for (const o of graph.outputs) {
      const name = rename(o.name)
      if (names.has(name)) throw new Refusal('InvalidInput', field, `the project already has an output "${name}"; give another name`)
      names.add(name)
      edits.push({ SetOutput: { name, from: o.from } })
    }
  }
  const done = await applyToProject(pixl, project, edits)
  return { ...done, edits, project: { ...done.project, resources: { ...project.resources, ...resources } } }
}

/**
 * How each kind of file comes in: the call, the object its bytes are, and
 * whether its settings are the call's own fields or its `import`.
 */
const IMPORTS = Object.freeze({
  psd: { call: 'graphFromPsd', object: 'file', nested: false },
  gif: { call: 'graphFromGif', object: 'file', nested: false },
  tiff: { call: 'graphFromTiff', object: 'file', nested: false },
  eps: { call: 'graphFromEps', object: 'file', nested: false },
  gltf: { call: 'graphFromGltf', object: 'file', nested: false },
  pdf: { call: 'graphFromPdf', object: 'source', nested: true },
  ai: { call: 'graphFromAi', object: 'source', nested: true },
  svg: { call: 'graphFromSvg', object: 'source', nested: true },
  lottie: { call: 'graphFromLottie', object: 'source', nested: true },
})

/** The file `file` (`{ kind, bytes, settings, external }`, the host's) in `project`, its outputs under `name`. */
async function importFile(pixl, project, file, name, signal) {
  const how = IMPORTS[file.kind]
  if (!how) throw new TypeError(`ctx.files: "${file.kind}" is not one of ${Object.keys(IMPORTS).join(', ')}`)
  const namespace = uidOf(`import/${name}`)
  const request = how.nested ? { import: file.settings, namespace } : { ...file.settings, namespace }
  const external = Object.fromEntries(Object.entries(file.external ?? {}).map(([uri, bytes]) => [`external/${uri}`, bytes]))
  const { report, objects } = await pixl[how.call](request, { [how.object]: file.bytes, ...external }, how.nested ? cancelled(signal) : {})
  const parts = []
  const resources = {}
  for (const [key, object] of Object.entries(objects)) {
    const page = /^pages\/(\d+)\/graph$/.exec(key)
    if (key !== 'graph' && !page) {
      resources[key] = object
      continue
    }
    const at = page ? `${name}/${report.pages[Number(page[1])].page}` : name
    const graph = (await pixl.graphJson({}, { graph: object })).report
    parts.push({ graph, rename: (output) => (graph.outputs.length === 1 ? at : `${at}/${output}`) })
  }
  return { ...(await joined(pixl, project, parts, resources, 'name')), report }
}

/** What each builder's JSON is, and the call that lowers it. */
const BUILDERS = Object.freeze({
  document: { call: 'graphFromDocument', type: 'Document' },
  comp: { call: 'graphFromComp', type: 'Comp' },
  timeline: { call: 'graphFromTimeline', type: 'Timeline' },
})

/** The document, comp or timeline `value` in `project` as `name`; `settings` is the rest of the call's request, the host's. */
async function compose(pixl, project, as, value, settings, name) {
  const { call, type } = BUILDERS[as]
  const [p] = check({ $ref: `#/$defs/${type}` }, value, schema)
  if (p) throw new Refusal('InvalidInput', `value${p.path === '/' ? '' : p.path}`, p.message)
  // Before lowering, which reads a picture it names.
  holdPaths(heldBy(project.graph), value, 'value')
  const { objects } = await pixl[call]({ ...settings, [as]: value, namespace: uidOf(`compose/${name}`) })
  const graph = (await pixl.graphJson({}, { graph: objects.graph })).report
  return joined(pixl, project, [{ graph, rename: (output) => (graph.outputs.length === 1 ? name : `${name}/${output}`) }], {}, 'name')
}

/** Node `uid`'s size at `at`; null for a value with none. */
async function extentOf(pixl, project, uid, at) {
  const { graph, resources } = project
  return (await pixl.extent({ node: uid, at }, { ...resources, graph: await load(pixl, graph) })).report
}

/**
 * Render output `output` of `project`.
 *
 * - `run`: the host's `{ threads, limits, placement, gpu, cache, sessions,
 *   signal }`, as `renderPhoto` takes them.
 * - `asked`: `{ output, at, span, roi, scale, file }`; `file` is an
 *   `EncodeFile` payload that writes a picture, or null for the value itself.
 *
 * Resolves the output's own report and every object the render made.
 */
async function renderProject(pixl, project, run, { output, at, span, roi, scale, file }) {
  let { graph } = project
  let made = output
  if (file) {
    made = `${output} (file)`
    const from = graph.outputs.find((o) => o.name === output).from
    const node = { uid: uidOf(`file/${output}`), name: made, kind: { EncodeFile: file }, curves: [], inputs: [{ port: 'image', from }] }
    graph = { nodes: [...graph.nodes, node], outputs: [...graph.outputs, { name: made, from: node.uid }] }
  }
  const { report, objects } = await pixl.render(
    { outputs: [made], keep: [], at, span, roi, scale, placement: placed(run.placement, graph), threads: { Scoped: run.threads }, limits: run.limits },
    { ...project.resources, ...modelObjects(run.sessions), graph: await load(pixl, graph), gpu: run.placement === 'Cpu' ? null : run.gpu, cache: run.cache },
    cancelled(run.signal),
  )
  return { value: report.outputs[made], objects }
}

module.exports = { kindOf, nodeOf, signature, wiring, hostPaths, holdPaths, applyToProject, undoInProject, importFile, compose, extentOf, renderProject, IMPORTS, BUILDERS }
