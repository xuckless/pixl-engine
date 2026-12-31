'use strict'
// The project's tools without the engine: what they say of its node kinds,
// and that no edit can name a file, a library or a model the host did not.
const test = require('node:test')
const assert = require('node:assert/strict')
const { run } = require('..')
const { hostPaths, applyToProject, undoInProject } = require('../project')
const { check } = require('../schema-check')
const schema = require('../manifest/engine.schema.json')

const UID = '0'.repeat(31) + '1'
const source = (path) => ({ uid: UID, name: 'photo', kind: { DecodeFile: { source: { Path: path }, input: 'Jpeg', colour: 'Embedded', gain_map: null, scale: 'Full' } }, curves: [], inputs: [] })

/** A binding whose edits replace, remove and add nodes, and answer the undo of a removal. */
const pixl = {
  graph: async ({ graph }) => ({ objects: { graph } }),
  graphJson: async (_, { graph }) => ({ report: graph }),
  nodePorts: async () => ({ report: { ports: [], output: 'Image' } }),
  applyEdits: async ({ edits }, { graph }) => {
    let nodes = graph.nodes
    const undo = []
    for (const { ReplaceNode, RemoveNode, AddNode } of edits) {
      if (ReplaceNode) nodes = nodes.map((n) => (n.uid === ReplaceNode.node.uid ? ReplaceNode.node : n))
      if (RemoveNode) {
        const index = nodes.findIndex((n) => n.uid === RemoveNode.uid)
        undo.unshift({ AddNode: { node: nodes[index], index } })
        nodes = nodes.filter((_, i) => i !== index)
      }
      if (AddNode) nodes = [...nodes.slice(0, AddNode.index), AddNode.node, ...nodes.slice(AddNode.index)]
    }
    return { report: { undo }, objects: { graph: { ...graph, nodes } } }
  },
}
const ctx = () => ({ pixl, project: { graph: { nodes: [source('/photos/a.jpg')], outputs: [] }, resources: {} }, files: {} })

test('every node kind is listed, and its schema comes with the types it uses', async () => {
  const all = await run('describe_kinds', {}, {})
  assert.equal(all.data.kinds.length, schema.$defs.NodeKind.oneOf.length)
  assert.deepEqual(all.data.kinds.filter((k) => !k.about).map((k) => k.name), [])
  const { data } = await run('describe_kinds', { names: ['Composite'] }, {})
  assert.ok('Composite' in data.schemas)
  assert.ok('Blend' in data.types || data.more.includes('Blend'))
  const unknown = await run('describe_kinds', { names: ['Teleport'] }, {})
  assert.deepEqual([unknown.error.code, unknown.error.field], ['NotFound', 'names/0'])
})

test('an edit is held to the engine\'s own Edit', async () => {
  const bad = await run('edit_project', { edits: [{ SetParam: { uid: 'x', path: '/a', value: 1 } }] }, ctx())
  assert.deepEqual([bad.error.code, bad.error.field], ['InvalidInput', 'edits/0/SetParam/uid'])
})

test('no edit opens a file the project does not hold', async () => {
  const replace = (path) => run('edit_project', { edits: [{ ReplaceNode: { uid: UID, node: source(path) } }] }, ctx())
  const other = await replace('/home/me/secret.jpg')
  assert.deepEqual([other.error.code, other.error.field], ['NoConsent', `nodes[${UID}].kind`])
  assert.doesNotMatch(JSON.stringify(other), /secret/)
})

test('hostPaths knows every field of the engine that names a file', () => {
  // Each string field whose name or words speak of a path, a library or a
  // directory, held against what hostPaths looks for; the rest are here by name.
  const inGraph = new Set(['ParamCurve.path', 'Edit.path'])
  const missed = []
  const walk = (def, node) => {
    if (!node || typeof node !== 'object') return
    for (const [field, v] of Object.entries(node.properties || {})) {
      const text = v.type === 'string' || (Array.isArray(v.type) && v.type.includes('string'))
      // A tagged variant (`{ Png: … }`) says what its one field is on its branch.
      const branch = Object.keys(node.properties).length === 1 ? node.description || '' : ''
      const speaks = /path|library|director|file name/i.test(`${field} ${v.description || ''}`) || /on disk/i.test(branch)
      if (text && speaks && !inGraph.has(`${def}.${field}`) && hostPaths({ [field]: 'x' }).size === 0) missed.push(`${def}.${field}`)
    }
    for (const v of Object.values(node)) Array.isArray(v) ? v.forEach((x) => walk(def, x)) : walk(def, v)
  }
  // Only what a node or a document can hold.
  const reached = new Set()
  const queue = ['NodeKind', 'ConvertRequest']
  while (queue.length) {
    const name = queue.pop()
    if (reached.has(name)) continue
    reached.add(name)
    for (const m of JSON.stringify(schema.$defs[name]).matchAll(/"#\/\$defs\/([^"]+)"/g)) queue.push(m[1])
  }
  for (const name of reached) walk(name, schema.$defs[name])
  assert.deepEqual(missed, [])
})

test('every way the engine names a host file is one hostPaths finds', () => {
  const named = [
    { Png: '/x' }, { Tiff: '/x' }, { Jxl: '/x' }, // RasterRef
    { Path: '/x' }, // Source, FileSource, Sink, LutRef
    { model_path: '/x' }, { runtime_library: '/x' }, { tokenizer_path: '/x' }, { dir: '/x' },
  ]
  for (const value of named) assert.deepEqual([...hostPaths([{ deep: value }])], ['/x'], JSON.stringify(value))
  assert.deepEqual([...hostPaths({ encode: { Png: { compression: 'Fast', filter: 'NoFilter' } } })], [], 'an encoder is no file')
})

test('compose reads nothing the project does not hold: refused before it is lowered', async () => {
  const image = { name: 'l', enabled: true, opacity: 1, blend: { mode: 'Normal', space: 'LinearWorking' }, transform: { offset: [0, 0], scale: [1, 1], rotation_degrees: 0, anchor: [0, 0] }, kind: { Image: { source: { Png: '/home/me/secret.png' }, resampler: 'Bilinear' } }, styles: [], liquify: [] }
  const lowering = { ...pixl, graphFromDocument: async () => assert.fail('lowered') }
  const a = await run('compose', { as: 'document', name: 'page', value: { width: 10, height: 10, layers: [image] } }, { ...ctx(), pixl: lowering, settings: { compose: { document: {} } } })
  assert.deepEqual([a.error.code, a.error.field], ['NoConsent', 'value'])
  assert.doesNotMatch(JSON.stringify(a), /secret/)
})

test('the host\'s undo brings a removed file back; an agent\'s edit cannot', async () => {
  const project = ctx().project
  const removed = await applyToProject(pixl, project, [{ RemoveNode: { uid: UID } }])
  assert.deepEqual(removed.project.graph.nodes, [])
  await assert.rejects(applyToProject(pixl, removed.project, removed.undo), { code: 'NoConsent' })
  const back = await undoInProject(pixl, removed.project, removed.undo)
  assert.deepEqual(back.project.graph.nodes, project.graph.nodes)
})

test('a cropped output is rendered no denser than what it was cut from, without consent', async () => {
  const cut = '0'.repeat(31) + '2'
  const nodes = [source('/photos/a.jpg'), { uid: cut, name: 'cut', kind: { Crop: {} }, curves: [], inputs: [{ port: 'image', from: UID }] }]
  const scales = []
  const rendering = {
    ...pixl,
    extent: async ({ node }) => ({ report: node === UID ? { x: 0, y: 0, width: 4000, height: 3000 } : { x: 0, y: 0, width: 400, height: 300 } }),
    render: async ({ scale }) => {
      scales.push(scale)
      return { report: { outputs: { 'o (file)': { bytes: 'b' } } }, objects: { b: Buffer.from('b') } }
    },
  }
  const settings = { host: { threads: 1, limits: null, placement: 'Cpu' }, project: { longest: 1024, file: { encode: { Png: {} } } } }
  for (const full_resolution of [false, true]) {
    const a = await run('render_output', { output: 'o', at: { ticks: 0, timescale: 1 } }, { pixl: rendering, settings, consent: { full_resolution }, project: { graph: { nodes, outputs: [{ name: 'o', from: cut }] }, resources: {} } })
    assert.equal(a.ok, true, JSON.stringify(a.error))
  }
  assert.deepEqual(scales, [{ num: 1024, den: 4000 }, { num: 1, den: 1 }])
})

test('a tuple and a pattern are checked', () => {
  const pair = { type: 'array', prefixItems: [{ type: 'string' }, { type: 'integer' }], minItems: 2, maxItems: 2 }
  assert.deepEqual(check(pair, ['a', 1]), [])
  assert.equal(check(pair, ['a', 'b'])[0].path, '/1')
  assert.equal(check({ type: 'string', pattern: '^[0-9a-f]+$' }, 'xyz').length, 1)
})
