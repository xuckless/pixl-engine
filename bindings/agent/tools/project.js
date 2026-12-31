'use strict'
// The project: any graph of the engine, by its nodes and edits. The agent
// reads what there is, learns a node kind from the engine's own schema, edits
// by UID and looks (or listens) at an output. Beside common.js's context:
//
//   project    { graph, resources } (project.js)
//   files      { [name]: { kind, bytes, settings, external } }: the files the
//              agent may bring in, `kind` a row of project.js's IMPORTS and
//              `settings` that call's request without its namespace
//   settings   { project: { longest, file: the EncodeFile payload a preview is
//                written with }, compose: { document, comp, timeline: the
//                rest of each builder's request } }

const schema = require('../manifest/engine.schema.json')
const { ok, Refusal } = require('./answer')
const { consented, needCtx } = require('./common')
const { mimeOf } = require('../engine')
const { kindOf, nodeOf, signature, wiring, applyToProject, importFile, compose, extentOf, renderProject, BUILDERS } = require('../project')

const PAGE = 60
/** The most characters of types one answer explains. */
const TYPES = 24000

const UID = { type: 'string', minLength: 32, maxLength: 32 }
const TIME = {
  type: 'object',
  description: 'A time: ticks / timescale seconds.',
  properties: { ticks: { type: 'integer' }, timescale: { type: 'integer', minimum: 1 } },
  required: ['ticks', 'timescale'],
  additionalProperties: false,
}
const NAME = { type: 'string', minLength: 1, maxLength: 80 }

/** Every node kind, by name: its schema's branch of `NodeKind`. */
const KINDS = new Map(schema.$defs.NodeKind.oneOf.map((b) => [b.required[0], b]))

const typeNames = (value) => [...new Set([...JSON.stringify(value).matchAll(/"#\/\$defs\/([^"]+)"/g)].map((m) => m[1]))]
/** A kind's payload, or a type by name. */
const defOf = (name) => {
  const def = KINDS.has(name) ? KINDS.get(name).properties[name] : Object.hasOwn(schema.$defs, name) ? schema.$defs[name] : null
  return def && def.$ref ? schema.$defs[typeNames(def)[0]] : def
}
const firstLine = (text) => (text || '').split('\n\n')[0].replace(/\s+/g, ' ').slice(0, 160)

const runOf = (ctx) => ({ ...ctx.settings.host, gpu: ctx.gpu ?? null, cache: ctx.cache ?? null, sessions: ctx.sessions, signal: ctx.signal })

function outputNode(ctx, name) {
  const { graph } = ctx.project
  const found = graph.outputs.find((o) => o.name === name)
  if (!found) throw new Refusal('NotFound', 'output', `the project has no output "${name}"`, graph.outputs.map((o) => o.name))
  return nodeOf(graph, found.from)
}

const describeProject = {
  name: 'describe_project',
  title: 'Describe the project',
  description:
    'Start here for a project (a document, a comp, a timeline, a scene, a sound). Lists its named outputs, its nodes by UID (kind, name, what each port reads, which values are animated), the keys of the pictures, fonts and sounds it holds, and the files you may import. Narrow with kind or search (a part of a name or UID); page with offset.',
  input_schema: {
    type: 'object',
    properties: { kind: NAME, search: NAME, offset: { type: 'integer', minimum: 0 } },
    additionalProperties: false,
  },
  async run(input, ctx) {
    needCtx(ctx, 'describe_project', ['project.graph', 'project.resources', 'files'])
    const { graph, resources } = ctx.project
    const wanted = (input.search || '').toLowerCase()
    const found = graph.nodes.filter((n) => (!input.kind || kindOf(n) === input.kind) && (!wanted || `${n.name} ${n.uid}`.toLowerCase().includes(wanted)))
    const offset = input.offset ?? 0
    const nodes = found.slice(offset, offset + PAGE).map((n) => ({ uid: n.uid, name: n.name, kind: kindOf(n), inputs: n.inputs, animated: n.curves.map((c) => c.path) }))
    return ok({
      summary: `${graph.nodes.length} nodes and ${graph.outputs.length} outputs${found.length === graph.nodes.length ? '' : `; ${found.length} match`}.`,
      data: { outputs: graph.outputs, nodes, matching: found.length, offset, resources: Object.keys(resources), files: Object.entries(ctx.files).map(([name, f]) => ({ name, kind: f.kind })) },
      next: [
        { tool: 'render_output', why: 'see or measure an output' },
        { tool: 'read_nodes', why: "read a node's values before changing them" },
        { tool: 'describe_kinds', why: 'learn what a node kind does and holds' },
      ],
    })
  },
}

const readNodes = {
  name: 'read_nodes',
  title: 'Read nodes',
  description: 'The whole of up to 20 nodes by UID: every value they hold, their curves and inputs, the ports they have now and what they make. Read a node before you set one of its values.',
  input_schema: { type: 'object', properties: { uids: { type: 'array', items: UID, minItems: 1, maxItems: 20 } }, required: ['uids'], additionalProperties: false },
  async run(input, ctx) {
    needCtx(ctx, 'read_nodes', ['pixl', 'project.graph'])
    const nodes = []
    for (const [i, uid] of input.uids.entries()) {
      const node = nodeOf(ctx.project.graph, uid)
      if (!node) throw new Refusal('NotFound', `uids/${i}`, `no node has uid ${uid}`)
      nodes.push({ ...node, ...(node.kind.Plugin ? {} : await signature(ctx.pixl, node)) })
    }
    return ok({ summary: `${nodes.length} node${nodes.length === 1 ? '' : 's'}: ${nodes.map(kindOf).join(', ')}.`, data: { nodes }, next: [{ tool: 'edit_project', why: 'change them by UID' }] })
  },
}

const describeKinds = {
  name: 'describe_kinds',
  title: 'Describe node kinds',
  description:
    "The engine's node kinds: pictures, masks, paint, vector shapes, text, effects, time, 3D, sound, files. With search, the kinds whose name or description holds the word (no search lists them all). With names, the full JSON schema of up to 4 kinds, or of types they mention, with the types they use; a type listed in more is asked for by name.",
  input_schema: {
    type: 'object',
    properties: { search: NAME, names: { type: 'array', items: NAME, minItems: 1, maxItems: 4 } },
    additionalProperties: false,
  },
  async run(input) {
    if (!input.names) {
      const word = (input.search || '').toLowerCase()
      const kinds = [...KINDS.keys()].map((name) => ({ name, about: firstLine(defOf(name).description) })).filter((k) => `${k.name} ${k.about}`.toLowerCase().includes(word))
      return ok({ summary: `${kinds.length} of ${KINDS.size} node kinds.`, data: { kinds }, next: [{ tool: 'describe_kinds', why: 'ask for a kind by names to see its values' }] })
    }
    const schemas = {}
    for (const [i, name] of input.names.entries()) {
      if (!defOf(name)) throw new Refusal('NotFound', `names/${i}`, `the engine has no kind or type "${name}"`)
      schemas[name] = defOf(name)
    }
    const types = {}
    const more = []
    let left = TYPES - JSON.stringify(schemas).length
    // Nearest first, so what is left out is what lies deepest.
    for (const queue = typeNames(schemas); queue.length; ) {
      const name = queue.shift()
      if (name in types || name in schemas || more.includes(name)) continue
      const def = schema.$defs[name]
      left -= JSON.stringify(def).length
      if (left < 0) more.push(name)
      else {
        types[name] = def
        queue.push(...typeNames(def))
      }
    }
    return ok({ summary: `${input.names.join(', ')}, with ${Object.keys(types).length} types.`, data: { schemas, types, more }, next: [{ tool: 'edit_project', why: 'add a node with AddNode, or set a value with SetParam' }] })
  },
}

/** What an edit touches: a node's UID, or null for the outputs. */
const touchedUid = (edit) => {
  const [e] = Object.values(edit)
  return e.uid ?? e.node?.uid ?? null
}

const editProject = {
  name: 'edit_project',
  title: 'Edit the project',
  description:
    "Changes the project by the engine's own edits, all or none, in order: SetParam { uid, path, value } (path is a JSON pointer into the node's values), SetCurve (animate a value), AddNode { node, index }, RemoveNode, Connect { uid, port, from }, Rename, MoveNode, SetOutput, ReplaceNode. Mint a new node's uid yourself: 32 random hex digits, kept for good. The answer lists open or mismatched ports in warnings and holds the undo.",
  input_schema: {
    type: 'object',
    properties: { edits: { type: 'array', items: { type: 'object', description: "One Edit: { SetParam: { … } }. describe_kinds with names ['Edit'] gives every form." }, minItems: 1, maxItems: 200 } },
    required: ['edits'],
    additionalProperties: false,
  },
  async run(input, ctx) {
    needCtx(ctx, 'edit_project', ['pixl', 'project.graph', 'project.resources'])
    const { project, undo } = await applyToProject(ctx.pixl, ctx.project, input.edits)
    const uids = [...new Set(input.edits.map(touchedUid).filter(Boolean))]
    return ok({
      summary: `${input.edits.length} edit${input.edits.length === 1 ? '' : 's'} applied.`,
      data: { edits: input.edits, undo },
      project,
      changed: uids.map((uid) => `nodes[${uid}]`),
      warnings: await wiring(ctx.pixl, project.graph, uids),
      next: [{ tool: 'render_output', why: 'check what it changed' }],
    })
  },
}

/** How a brought-in part reads: its new outputs. */
const added = (before, after) => after.graph.outputs.filter((o) => !before.graph.outputs.some((b) => b.name === o.name))

const importTool = {
  name: 'import_file',
  title: 'Import a file',
  description:
    'Brings one of the files the user gave (describe_project lists them: PSD, TIFF, GIF, EPS, PDF, AI, SVG, Lottie, glTF) into the project as editable nodes, its outputs under the name you give. Nothing it adds is shown until you connect it: use an output as the input of another node with edit_project.',
  input_schema: { type: 'object', properties: { file: NAME, name: NAME }, required: ['file', 'name'], additionalProperties: false },
  async run(input, ctx) {
    needCtx(ctx, 'import_file', ['pixl', 'project.graph', 'project.resources', 'files'])
    const file = Object.hasOwn(ctx.files, input.file) ? ctx.files[input.file] : null
    if (!file) throw new Refusal('NotFound', 'file', `the user gave no file "${input.file}"`, Object.keys(ctx.files))
    const { project, undo, edits, report } = await importFile(ctx.pixl, ctx.project, file, input.name, ctx.signal)
    const outputs = added(ctx.project, project)
    const left = [report.notes, report.skipped].flat().filter(Boolean)
    return ok({
      summary: `"${input.file}" is in the project as ${outputs.map((o) => `"${o.name}"`).join(', ')}.`,
      data: { outputs, nodes: project.graph.nodes.length - ctx.project.graph.nodes.length, report, edits, undo },
      project,
      changed: outputs.map((o) => `outputs/${o.name}`),
      warnings: left.map((l) => (typeof l === 'string' ? l : JSON.stringify(l))),
      next: [{ tool: 'render_output', why: 'see it' }],
    })
  },
}

const composeTool = {
  name: 'compose',
  title: 'Compose',
  description:
    "Adds a whole document (layered page), comp (motion graphics) or timeline (clips, transitions, sound) from the engine's high-level JSON, which it turns into nodes; its outputs take the name you give. Shorter than building the nodes one by one. describe_kinds with names ['Document'], ['Comp'] or ['Timeline'] gives the form of value.",
  input_schema: {
    type: 'object',
    properties: { as: { enum: Object.keys(BUILDERS) }, value: { type: 'object' }, name: NAME },
    required: ['as', 'value', 'name'],
    additionalProperties: false,
  },
  async run(input, ctx) {
    needCtx(ctx, 'compose', ['pixl', 'project.graph', 'project.resources', `settings.compose.${input.as}`])
    const { project, undo, edits } = await compose(ctx.pixl, ctx.project, input.as, input.value, ctx.settings.compose[input.as], input.name)
    const outputs = added(ctx.project, project)
    return ok({
      summary: `The ${input.as} is in the project as ${outputs.map((o) => `"${o.name}"`).join(', ')}.`,
      data: { outputs, nodes: project.graph.nodes.length - ctx.project.graph.nodes.length, edits, undo },
      project,
      changed: outputs.map((o) => `outputs/${o.name}`),
      next: [{ tool: 'render_output', why: 'see it' }],
    })
  },
}

/** The kinds that cut a part out of a picture. */
const CUTS = ['Crop', 'Framing']

/** The longest side of what a cut at or above `node` is taken from; 0 without one. */
async function uncutSide(pixl, project, node, at) {
  const seen = new Set()
  const queue = [node.uid]
  let side = 0
  while (queue.length) {
    const n = nodeOf(project.graph, queue.pop())
    if (!n || seen.has(n.uid)) continue
    seen.add(n.uid)
    for (const { from } of n.inputs) {
      queue.push(from)
      if (!CUTS.includes(kindOf(n))) continue
      const extent = await extentOf(pixl, project, from, at)
      if (extent) side = Math.max(side, extent.width, extent.height)
    }
  }
  return side
}

const decibels = (v) => (v > 0 ? Number((20 * Math.log10(v)).toFixed(1)) : null)

/** What an agent can read of a sound: each channel's peak and level, in dB of full scale (null for silence). */
function levels(samples, channels) {
  return Array.from({ length: channels }, (_, c) => {
    let peak = 0
    let sum = 0
    for (let i = c; i < samples.length; i += channels) {
      peak = Math.max(peak, Math.abs(samples[i]))
      sum += samples[i] * samples[i]
    }
    return { peak_db: decibels(peak), rms_db: decibels(Math.sqrt(sum / (samples.length / channels))) }
  })
}

const renderOutput = {
  name: 'render_output',
  title: 'Render an output',
  description:
    'Renders one named output at a time: a picture comes back at the preview size, a sound as its levels over seconds (required for a sound), anything else (a number, a measurement, text metrics) as its value. Call it after edits to check them. at is the time of the frame or where the sound starts.',
  input_schema: {
    type: 'object',
    properties: { output: NAME, at: TIME, seconds: { type: 'number', minimum: 0.01, maximum: 60 } },
    required: ['output', 'at'],
    additionalProperties: false,
  },
  async run(input, ctx) {
    needCtx(ctx, 'render_output', ['pixl', 'project.graph', 'project.resources', 'settings.host', 'settings.project'])
    const node = outputNode(ctx, input.output)
    const type = node.kind.Plugin ? null : (await signature(ctx.pixl, node)).output
    const asked = { output: input.output, at: input.at, span: 'Instant', roi: null, scale: { num: 1, den: 1 }, file: null }
    const next = [{ tool: 'edit_project', why: 'change what it shows' }]
    if (type === 'Audio') {
      if (input.seconds === undefined) throw new Refusal('InvalidInput', 'seconds', 'a sound is rendered over a length; state it')
      const duration = { ticks: Math.round(input.seconds * 1000), timescale: 1000 }
      const { value, objects } = await renderProject(ctx.pixl, ctx.project, runOf(ctx), { ...asked, span: { Interval: { duration } } })
      const { samples } = (await ctx.pixl.soundSamples({}, { sound: objects[value.sound] })).objects
      const channels = levels(samples, value.channels)
      return ok({ summary: `"${input.output}": ${input.seconds} s of sound, ${channels.map((c) => (c.peak_db === null ? 'silent' : `peak ${c.peak_db} dB`)).join(' and ')}.`, data: { type, rate: value.rate, channels }, next })
    }
    if (type === 'Image') {
      const { longest, file } = ctx.settings.project
      const extent = await extentOf(ctx.pixl, ctx.project, node.uid, input.at)
      // Without consent a crop keeps the sampling density of what it was cut from.
      const uncut = consented(ctx) ? 0 : await uncutSide(ctx.pixl, ctx.project, node, input.at)
      const side = Math.max(uncut, extent ? extent.width : 0, extent ? extent.height : 0)
      const scale = side > longest ? { num: longest, den: side } : asked.scale
      const { value, objects } = await renderProject(ctx.pixl, ctx.project, runOf(ctx), { ...asked, scale, file })
      return ok({ summary: `"${input.output}", ${extent ? `${extent.width} × ${extent.height}` : 'its size not known before the render'}.`, data: { type, extent }, preview: { image: objects[value.bytes], mime: mimeOf(file.encode) }, next })
    }
    const { value } = await renderProject(ctx.pixl, ctx.project, runOf(ctx), asked)
    return ok({ summary: `"${input.output}" is a ${value.type}.`, data: value, next })
  },
}

const exportOutput = {
  name: 'export_output',
  title: 'Propose an export',
  description:
    "Proposes writing a picture output as a file in one of the app's formats, at full size. Nothing is written: the app shows the user the proposal and writes the file once they agree.",
  input_schema: { type: 'object', properties: { output: NAME, at: TIME, format: NAME }, required: ['output', 'at', 'format'], additionalProperties: false },
  async run(input, ctx) {
    needCtx(ctx, 'export_output', ['pixl', 'project.graph', 'settings.project', 'settings.export.formats'])
    const node = outputNode(ctx, input.output)
    const { formats } = ctx.settings.export
    if (!Object.hasOwn(formats, input.format)) throw new Refusal('InvalidInput', 'format', `the app writes no "${input.format}"`, Object.keys(formats))
    const type = node.kind.Plugin ? null : (await signature(ctx.pixl, node)).output
    if (type !== 'Image') throw new Refusal('Unsupported', 'output', `"${input.output}" is ${type ?? 'a plug-in\'s'}, not a picture`)
    const file = { ...ctx.settings.project.file, encode: formats[input.format] }
    const request = { output: input.output, at: input.at, span: 'Instant', roi: null, scale: { num: 1, den: 1 }, file }
    return ok({ summary: `"${input.output}" as ${input.format}, for the user to confirm.`, data: { request, format: input.format } })
  },
}

module.exports = { describeProject, readNodes, describeKinds, editProject, importTool, composeTool, renderOutput, exportOutput }
