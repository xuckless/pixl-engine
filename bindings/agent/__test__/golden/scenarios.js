'use strict'
// The human path's scenarios on the fake engine: 0.21's no-brain `auto()` and
// `select()` were recorded on these (golden/0.21.json, by record-0.21.js at
// pixl-auto 0.21.0, commit 4579948), and pixl-agent must give the same.
const { fakeEngine, goodShape } = require('../fake')
const { route } = require('../../route')
const PRESENT = 0.005

const base = (over = {}) => ({ phrases: [], scope: { scene: 'beach', camera: 'X100V' }, notes: [], offsets: [], find_timeout_ms: null, ...over })
const dog = { label: 'dog', finder: 'box', prompt: null, box: [0.2, 0.2, 0.3, 0.3], intent: 'select the dog', subject: false }

const AUTO = {
  'planes, subject and phrases': () => ({
    ...base({ phrases: ['red couch', 'Sky', 'exposure'] }),
    engine: fakeEngine({
      finds: { sky: {}, vegetation: {}, subject: {}, text: { confidence: { value: 0.1, measure: 'score' } } },
      shapes: { 'vegetation@0.5': { ...goodShape, area_fraction: PRESENT / 2 } },
      subject: { png: Buffer.from('s'), threshold: 0.5 },
      compare: { iou: 0.9 },
    }),
  }),
  'every plane, a disagreeing partner': () => ({
    ...base({ phrases: ['dog'] }),
    engine: fakeEngine({
      finds: { sky: {}, vegetation: {}, water: {}, hair: {}, face_skin: {}, body_skin: {}, clothes: {}, subject: {}, text: {}, box: {} },
      subject: { png: Buffer.from('s'), threshold: 0.5 },
      compare: { iou: 0.4 },
    }),
  }),
  'offsets and notes on a plain run': () => ({
    ...base({
      phrases: ['water'],
      notes: [{ scope: { scene: 'beach', camera: null }, text: 'keep it bright' }],
      offsets: [{ scope: { scene: 'beach', camera: null }, worker: 'exposure', field: 'exposure', delta: 0.5, count: 3 }],
    }),
    engine: fakeEngine({ finds: { water: {}, text: {} }, compare: { iou: 0.8 } }),
  }),
  'a broken shape climbs the ladder': () => ({
    ...base({ phrases: ['lamp'] }),
    engine: fakeEngine({
      finds: { text: {}, subject: {} },
      shapes: { 'text@0.5': { ...goodShape, components: 400 }, 'text@0.3': { ...goodShape, components: 400 } },
      compare: { iou: 0.9 },
    }),
  }),
}

const SELECT = {
  'a box': () => ({ engine: fakeEngine({ finds: { box: {} } }), target: dog, find_timeout_ms: null }),
  'a typed word with its partner': () => ({ engine: fakeEngine({ finds: { water: {}, text: {} }, compare: { iou: 0.8 } }), target: route({ label: 'water', intent: 'calm it', subject: false }), find_timeout_ms: null }),
  'an off-frame box': () => ({ engine: fakeEngine({ finds: { box: {} } }), target: { ...dog, box: [0.9, 0.9, 0.3, 0.3] }, find_timeout_ms: null }),
  'a phrase that falls back': () => ({ engine: fakeEngine({ finds: { subject: {} }, compare: { iou: 0.9 } }), target: route({ label: 'red couch', intent: '', subject: false }), find_timeout_ms: null }),
}

/** A result as JSON (Buffers as their JSON), without what pixl-agent removed with the brain: the rephrase rung's record and the judge check's. */
function comparable(value) {
  return JSON.parse(JSON.stringify(value, (k, v) => {
    if (Array.isArray(v)) return v.filter((x) => !(x && ((x.rung === 'rephrase') || (x.name === 'judge'))))
    return v
  }))
}

module.exports = { AUTO, SELECT, comparable }
