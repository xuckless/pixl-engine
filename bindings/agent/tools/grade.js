'use strict'
// The agent's layers: `agent` (the whole photo) and `agent: <mask>` (a named
// mask's), nodes after the host's whole grade, the whole photo's first. Inside
// each, two stages (linear light, then the look), each holding at most one op
// of a kind, in controls.js's order. The host's layers are never changed.

const { OPS, spaceOf, LINEAR } = require('../controls')
const { layerNode, layerOf } = require('../graph')

const PHOTO = 'photo'
const layerName = (on) => (on === PHOTO ? 'agent' : `agent: ${on}`)
const same = (a, b) => JSON.stringify(a) === JSON.stringify(b)
const variantOf = (op) => Object.keys(op)[0]

/** The agent's layer for `on` ('photo' or a mask name), or null. */
const findLayer = (doc, on) => doc.layers.map(layerOf).find((l) => l.name === layerName(on)) || null

/** That layer, made when there is none. */
function ensureLayer(doc, on, maskJson) {
  const held = findLayer(doc, on)
  if (held) return held
  const layer = { name: layerName(on), enabled: true, opacity: 1, mask: maskJson, blend: { mode: 'Normal', space: LINEAR }, stages: [] }
  doc.layers.splice(on === PHOTO ? 0 : doc.layers.length, 0, layerNode(layer))
  return layer
}

/** `layer`'s stage for `stage` ('linear' | 'look'), or null. */
const findStage = (layer, stage) => layer.stages.find((s) => same(s.space, spaceOf(stage))) || null

/** That stage, made in order when there is none. */
function ensureStage(layer, stage) {
  const held = findStage(layer, stage)
  if (held) return held
  const made = { space: spaceOf(stage), ops: [] }
  layer.stages.splice(stage === 'linear' ? 0 : layer.stages.length, 0, made)
  return made
}

/** Where `op` sits in its stage's canonical order. */
const rank = (op, stage) => OPS.findIndex((e) => e.op === op && e.stage === stage)

/** `op` in the place of the stage's op of its kind, or put in at its rank. */
function putOp(stageObj, stage, op) {
  const variant = variantOf(op)
  const held = stageObj.ops.findIndex((o) => variantOf(o) === variant)
  if (held >= 0) {
    stageObj.ops[held] = op
    return
  }
  const after = stageObj.ops.findIndex((o) => rank(variantOf(o), stage) > rank(variant, stage))
  stageObj.ops.splice(after < 0 ? stageObj.ops.length : after, 0, op)
}

/** The op `variant` of `on`'s `stage`, or null. */
function findOp(doc, on, stage, variant) {
  const layer = findLayer(doc, on)
  const held = layer && findStage(layer, stage)
  return (held && held.ops.find((o) => variantOf(o) === variant)) || null
}

/** Take that op out. */
function dropOp(doc, on, stage, variant) {
  const held = findStage(findLayer(doc, on), stage)
  held.ops = held.ops.filter((o) => variantOf(o) !== variant)
}

/** Drops empty stages and the layers left with none. */
function tidy(doc) {
  for (const l of doc.layers.map(layerOf)) l.stages = l.stages.filter((s) => s.ops.length > 0)
  doc.layers = doc.layers.filter((n) => layerOf(n).stages.length > 0)
}

/** The layer of mask `name`, if there is one, given the mask's new JSON. */
function syncMaskLayer(doc, name, maskJson) {
  const layer = findLayer(doc, name)
  if (layer) layer.mask = maskJson
}

module.exports = { PHOTO, layerName, findLayer, ensureLayer, ensureStage, findOp, putOp, dropOp, tidy, syncMaskLayer, variantOf, same }
