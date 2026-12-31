'use strict'
// The edit document: what an agent edits is the engine's own JSON. A document
// is the look-bearing part of a `ConvertRequest`, field for field as the
// engine's serde writes it, the agent's layers as graph nodes, and the masks'
// records (the agent path's own, never sent to the engine):
//
//   { version: 2, raw, color, lens, framing, retouch, grade, enhance, upscaler,
//     output_sharpen, hdr, sdr, gain_map, overlays,
//     layers: [Node], masks: { [name]: record } }
//
// `grade` is the host's own and an agent never changes it. `layers` are the
// agent's, in painting order: each an `Adjustment` node of the engine's graph
// under a UID it keeps for good, so an edit names a layer by its UID and not
// by its place in a list.
//
// The host stores it and its history (undo is a stack of documents); a tool
// takes one in and gives a new one back, never changing the one it was given.
// A raster mask's plane is a file the tool wrote into the host's `workdir`.

const { check } = require('./schema-check')
const { uidOf, layerOf } = require('./graph')
const schema = require('./manifest/engine.schema.json')

/** The `ConvertRequest` fields a document holds, each verbatim. */
const ENGINE_FIELDS = Object.freeze(['raw', 'color', 'lens', 'framing', 'retouch', 'grade', 'enhance', 'upscaler', 'output_sharpen', 'hdr', 'sdr', 'gain_map', 'overlays'])

/**
 * A new document for a photo, from the host's starting point: `color` (the
 * engine's `ColorPolicy`, required), and any of the other engine fields
 * (`raw` for a RAW, `gain_map` for a photo with one, `framing` with the
 * photo's orientation, and so on). A field not given is null (its `None`);
 * nothing is chosen here.
 */
function newDocument(start) {
  if (!start || start.color === undefined) throw new TypeError('newDocument: color is required (the engine has no default ColorPolicy)')
  for (const k of Object.keys(start)) if (!ENGINE_FIELDS.includes(k)) throw new TypeError(`newDocument: ${k} is not a document field (${ENGINE_FIELDS.join(', ')})`)
  const doc = { version: 2, layers: [], masks: {} }
  for (const f of ENGINE_FIELDS) doc[f] = start[f] === undefined ? null : start[f]
  const problems = checkDocument(doc)
  if (problems.length) throw new TypeError(`newDocument: ${problems[0].path} ${problems[0].message}`)
  return doc
}

/** The fields of a document that are the agent path's own. */
const OWN_FIELDS = Object.freeze(['version', 'layers', 'masks'])

/** Every problem with the agent's layers: each one's node, its UID and its grade. */
function layerProblems(layers) {
  if (!Array.isArray(layers)) return [{ path: '/layers', message: 'must be a list of nodes' }]
  const shaped = layers.findIndex((n) => !n || !n.kind || !n.kind.Adjustment || !n.kind.Adjustment.layer)
  if (shaped >= 0) return [{ path: `/layers/${shaped}`, message: 'must be an Adjustment node' }]
  const strayed = layers.findIndex((n) => n.uid !== uidOf(layerOf(n).name))
  if (strayed >= 0) return [{ path: `/layers/${strayed}/uid`, message: "must be its layer's own" }]
  if (new Set(layers.map((n) => n.uid)).size !== layers.length) return [{ path: '/layers', message: 'holds a layer twice' }]
  return check({ $ref: '#/$defs/Grade' }, { layers: layers.map(layerOf) }, schema, '')
}

/** Every problem with a document: its shape, and each engine field against the engine's schema. */
function checkDocument(doc) {
  const problems = []
  if (!doc || typeof doc !== 'object') return [{ path: '/', message: 'must be a document object' }]
  if (doc.version !== 2) problems.push({ path: '/version', message: 'must be 2' })
  problems.push(...layerProblems(doc.layers))
  if (!doc.masks || typeof doc.masks !== 'object' || Array.isArray(doc.masks)) problems.push({ path: '/masks', message: 'must be an object of named masks' })
  for (const k of Object.keys(doc)) {
    if (!OWN_FIELDS.includes(k) && !ENGINE_FIELDS.includes(k)) problems.push({ path: `/${k}`, message: 'is not a document field' })
  }
  const request = schema.$defs.ConvertRequest.properties
  for (const f of ENGINE_FIELDS) {
    if (!(f in doc)) {
      problems.push({ path: `/${f}`, message: 'is missing (null for none)' })
      continue
    }
    problems.push(...check(request[f], doc[f], schema, `/${f}`))
  }
  return problems
}

/** A deep copy, so a tool never changes the document it was given. */
const copy = (doc) => JSON.parse(JSON.stringify(doc))

module.exports = { newDocument, checkDocument, layerProblems, copy, ENGINE_FIELDS }
