'use strict'
const test = require('node:test')
const assert = require('node:assert/strict')
const { fakeEngine, goodShape } = require('./fake')
const { auto, select, route, PRESENT } = require('..')

const base = (over = {}) => ({ phrases: [], find_timeout_ms: null, ...over })

test('auto: the named planes the photo holds, the subject plane, then the typed phrases', async () => {
  const engine = fakeEngine({
    finds: { sky: {}, vegetation: {}, subject: {}, text: { confidence: { value: 0.1, measure: 'score' } } },
    // Vegetation is under the presence bar at its first threshold: not in the photo.
    shapes: { 'vegetation@0.5': { ...goodShape, area_fraction: PRESENT / 2 } },
    subject: { png: Buffer.from('s'), threshold: 0.5 },
    compare: { iou: 0.9 },
  })
  const r = await auto({ ...base({ phrases: ['red couch', 'Sky', 'exposure'] }), engine })
  assert.deepEqual(r.plan.targets.map((t) => t.label), ['sky', 'subject', 'red couch'])
  assert.deepEqual(Object.keys(r), ['proposal', 'plan', 'dropped'])
  const why = Object.fromEntries(r.dropped.map((d) => [d.label, d.reason]))
  assert.equal(why.Sky, 'a repeat of a target already found')
  assert.equal(why.exposure, 'names a tool, not a thing in the photo')
  // A plane whose model the host did not give is dropped with the engine's reason.
  assert.match(why.water, /its plane did not run: no model for water/)
  assert.ok(!('vegetation' in why), 'a plane under the bar is simply not offered')
  const byLabel = Object.fromEntries(r.proposal.scene.objects.map((o) => [o.label, o]))
  // The sky plane is the partner of the sky phrase (B1's keep table), and they agree.
  assert.equal(byLabel.sky.status, 'pass')
  // The subject plane has no independent finder: found, never confirmed.
  assert.equal(byLabel.subject.status, 'unconfirmed')
  // The typed phrase fails at both thresholds and climbs the ladder; no rung is a language model's.
  assert.deepEqual(byLabel['red couch'].attempts.map((a) => a.rung), ['find', 'threshold', 'box', 'fallback'])
  assert.equal(byLabel['red couch'].status, 'flag')
  assert.deepEqual(Object.keys(r.proposal), ['scene', 'flags', 'unconfirmed'], 'masks only: no brain, no edits')
  assert.deepEqual(r.proposal.flags.map((f) => f.target), ['red couch'])
})

test('select: the user named the target, the worker runs straight away and is still checked', async () => {
  const dog = { label: 'dog', finder: 'box', prompt: null, box: [0.2, 0.2, 0.3, 0.3], intent: 'select the dog', subject: false }
  const o = await select({ engine: fakeEngine({ finds: { box: {} } }), target: dog, find_timeout_ms: null })
  assert.equal(o.status, 'unconfirmed')
  // A typed word, routed by the host, brings its partner.
  const typed = route({ label: 'water', intent: 'calm it', subject: false })
  const w = await select({ engine: fakeEngine({ finds: { water: {}, text: {} }, compare: { iou: 0.8 } }), target: typed, find_timeout_ms: null })
  assert.equal(w.status, 'pass')
  // An off-frame box is clamped; a malformed target is refused by field.
  const off = await select({ engine: fakeEngine({ finds: { box: {} } }), target: { ...dog, box: [0.9, 0.9, 0.3, 0.3] }, find_timeout_ms: null })
  assert.deepEqual(off.attempts[0].box_clamped_from, [0.9, 0.9, 0.3, 0.3])
  await assert.rejects(select({ engine: fakeEngine(), target: { ...dog, box: null }, find_timeout_ms: null }), /select: target\/box the box finder needs a box/)
  await assert.rejects(select({ engine: fakeEngine(), target: { ...dog, box: [0.1, 0.1, 0, 0.2] }, find_timeout_ms: null }), /inside the frame/)
})

test('select: clicks go to the point finder as foreground clicks', async () => {
  const engine = fakeEngine({ finds: { point: {} } })
  const o = await select({ engine, target: { label: 'cup', finder: 'point', prompt: null, box: null, points: [[0.4, 0.5]], intent: '', subject: false }, find_timeout_ms: null })
  assert.equal(o.status, 'unconfirmed')
  assert.deepEqual(o.attempts[0].points, [[0.4, 0.5]])
  await assert.rejects(select({ engine, target: { label: 'cup', finder: 'point', prompt: null, box: null, intent: '', subject: false }, find_timeout_ms: null }), /the point finder needs points/)
})

test('auto and select refuse a missing or malformed argument by name', async () => {
  await assert.rejects(auto({ engine: fakeEngine() }), /auto: phrases is required/)
  await assert.rejects(auto({ ...base({ phrases: undefined }), engine: fakeEngine() }), /auto: phrases is required/)
  await assert.rejects(auto({ ...base({ phrases: ['sky', ' '] }), engine: fakeEngine() }), /phrases must be an array of non-empty strings/)
  await assert.rejects(auto({ ...base({ phrases: 'sky' }), engine: fakeEngine() }), /phrases must be an array/)
  await assert.rejects(select({ engine: fakeEngine(), target: { label: 'x' } }), /select: find_timeout_ms is required/)
  await assert.rejects(select({ engine: fakeEngine(), target: { label: 'x', finder: 'nope' }, find_timeout_ms: null }), /select: no finder nope/)
})
