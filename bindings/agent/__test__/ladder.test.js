'use strict'
const test = require('node:test')
const assert = require('node:assert/strict')
const { fakeEngine } = require('./fake')
const { newObject } = require('../scene')
const { findTarget, clampBox } = require('../ladder')
const { cascade, BARS, shapeCheck } = require('../checks')
const { route } = require('../route')

const target = (over = {}) => ({ label: 'sofa', finder: 'text', prompt: 'red sofa', box: null, intent: 'brighten the sofa', subject: false, ...over })
const run = async (engine, t) => {
  const o = newObject(t, 0)
  await findTarget(o, { engine, timeoutMs: null, signal: null })
  return o
}

test('a mask nothing independent checked is unconfirmed', async () => {
  const engine = fakeEngine({ finds: { text: {} } })
  const o = await run(engine, target())
  assert.equal(o.status, 'unconfirmed')
  assert.deepEqual(o.attempts.map((a) => [a.rung, a.result]), [['find', 'unconfirmed']])
  assert.deepEqual(o.checks.map((c) => [c.name, c.result]), [
    ['engine', 'pass'], ['shape', 'pass'], ['confidence', 'pass'], ['agreement', 'not_run'], ['depth', 'not_run'],
  ])
})

test('agreement with the partner confirms a mask; a disagreement leaves it unconfirmed, never climbing', async () => {
  const sky = route({ label: 'Sky', intent: 'darken it', subject: false })
  assert.deepEqual([sky.finder, sky.prompt, sky.partner], ['text', 'sky', 'sky'], 'B1: the sky keeps the phrase, the plane is its partner')
  const agree = fakeEngine({ finds: { sky: {}, text: {} }, compare: { iou: 0.9 } })
  const o = await run(agree, sky)
  assert.equal(o.status, 'pass')
  const a = o.checks.find((c) => c.name === 'agreement')
  assert.deepEqual([a.result, a.partner, a.value], ['pass', 'sky', 0.9])
  assert.equal(o.checks.find((c) => c.name === 'depth').result, 'not_run', 'no depth plane given')

  // The vegetation plane keeps the plane; its partner is the phrase, the cleaned label.
  const trees = route({ label: 'Background_Trees', intent: '', subject: false })
  const t = await run(fakeEngine({ finds: { vegetation: {}, text: {} }, compare: { iou: 0.9 } }), trees)
  assert.equal(t.status, 'pass')
  assert.equal(t.found_by.finder, 'vegetation')

  const disagree = fakeEngine({ finds: { sky: {}, text: {} }, compare: { iou: 0.1 } })
  const d = await run(disagree, sky)
  assert.equal(d.status, 'unconfirmed')
  assert.deepEqual(d.attempts.map((x) => [x.rung, x.result, x.failed]), [['find', 'unconfirmed', null]], 'a disagreement does not climb the ladder')
  const da = d.checks.find((c) => c.name === 'agreement')
  assert.equal(da.result, 'fail')
  assert.match(da.reason, /the partner sky disagreed: IoU 0.100 < 0.7541/)
  assert.equal(disagree.calls.filter((c) => c[0] === 'find' && c[1] === 'sky').length, 1, 'the partner is found once')
})

test('a partner whose model is missing leaves the mask unconfirmed, never passed', async () => {
  const sky = route({ label: 'sky', intent: '', subject: false })
  const e = new Error('no ref for sam3 or efficientsam3-ev-m'); e.code = 'MissingModel'
  const o = await run(fakeEngine({ finds: { sky: {}, text: e } }), sky)
  assert.equal(o.status, 'unconfirmed')
  assert.match(o.checks.find((c) => c.name === 'agreement').reason, /no ref for sam3/)
})

test('the ladder climbs in order and flags when nothing passes', async () => {
  const engine = fakeEngine({ finds: { text: { confidence: { value: 0.1, measure: 'score' } }, box: { confidence: { value: 0.1, measure: 'predicted_iou' } }, subject: { confidence: { value: 0.1, measure: 'certainty' } } } })
  const o = await run(engine, target({ box: [0.1, 0.1, 0.5, 0.5] }))
  assert.equal(o.status, 'flag')
  assert.deepEqual(o.attempts.map((a) => a.rung), ['find', 'threshold', 'box', 'fallback'])
  assert.deepEqual(o.attempts.map((a) => a.failed), ['confidence', 'confidence', 'confidence', 'confidence'])
  assert.deepEqual(o.attempts.slice(0, 2).map((a) => a.threshold), [0.5, 0.3])
})

test('a box running off the frame is clamped, and one wholly outside fails its rung', async () => {
  assert.deepEqual(clampBox([0.8, -0.1, 0.4, 0.5]), [0.8, 0, 0.19999999999999996, 0.4])
  assert.equal(clampBox([1.2, 0.1, 0.3, 0.3]), null)
  const engine = fakeEngine({ finds: { box: {} } })
  const o = await run(engine, target({ finder: 'box', prompt: null, box: [0.8, -0.1, 0.4, 0.5] }))
  assert.equal(o.status, 'unconfirmed')
  assert.deepEqual(o.attempts[0].box_clamped_from, [0.8, -0.1, 0.4, 0.5])
  assert.deepEqual(o.attempts[0].box, [0.8, 0, 0.19999999999999996, 0.4])
  const out = await run(fakeEngine({ finds: { box: {} } }), target({ finder: 'box', prompt: null, box: [1.2, 0.1, 0.3, 0.3] }))
  assert.equal(out.attempts[0].error, 'the box lies outside the frame')
})

test('a rung that does not apply is skipped with its reason', async () => {
  const engine = fakeEngine({ finds: { sky: new Error('no ref for dinov2-s-ade') } })
  const o = await run(engine, target({ label: 'sky', finder: 'sky', prompt: null }))
  assert.equal(o.status, 'flag')
  assert.deepEqual(o.attempts.map((a) => [a.rung, a.result]), [['find', 'fail'], ['threshold', 'skipped'], ['box', 'skipped'], ['fallback', 'skipped']])
  assert.equal(o.attempts[0].failed, 'engine')
  assert.match(o.attempts[0].error, /no ref for dinov2/)
})

test('the lower threshold rescues a mask the first one did not', async () => {
  const shapes = { 'sky@0.5': { pixels: 2, area_fraction: 0.0001, components: 1, largest_share: 1, holes: 0, hole_pixels: 0, bounds_normalised: null } }
  const engine = fakeEngine({ finds: { sky: {} }, shapes })
  const o = await run(engine, target({ label: 'sky', finder: 'sky', prompt: null }))
  assert.equal(o.status, 'unconfirmed')
  assert.deepEqual(o.attempts.map((a) => [a.rung, a.failed]), [['find', 'shape'], ['threshold', null]])
})

test('the bars are per kind: stuff in many pieces passes where a thing fails', async () => {
  const pieces = { pixels: 1000, area_fraction: 0.3, components: 40, largest_share: 0.45, holes: 9, hole_pixels: 10, bounds_normalised: null }
  const sky = await run(fakeEngine({ finds: { sky: {} }, shapes: { 'sky@0.5': pieces } }), target({ label: 'sky', finder: 'sky', prompt: null }))
  assert.equal(sky.kind, 'stuff')
  assert.equal(sky.attempts[0].failed, null)
  const thing = await run(fakeEngine({ finds: { text: {} }, shapes: { 'text@0.5': pieces, 'text@0.3': pieces } }), target())
  assert.equal(thing.attempts[0].failed, 'shape')
  assert.deepEqual([BARS.stuff.components, BARS.thing.components], [44, 20])
  assert.deepEqual(shapeCheck(pieces, BARS.thing), ['40 components > 20', 'largest share 0.450 < 0.5204'])
  assert.deepEqual(shapeCheck(pieces, BARS.stuff), [])
})

test("the subject's partner is the subject plane; depth runs for a thing when given", async () => {
  const engine = fakeEngine({ finds: { text: {} }, compare: { iou: 0.3 }, depth: { boundary_alignment: 0.8 } })
  const o = newObject(route({ label: 'dog', intent: '', subject: true }), 0)
  assert.equal(o.partner, 'subject')
  o.mask = { kind: 'plane', png: Buffer.from('m') }
  o.confidence = { value: 0.9, measure: 'score' }
  const ctx = { engine, threshold: 0.5, subjectPlane: { png: Buffer.from('s'), threshold: 0.5 }, depthPlane: { png: Buffer.from('d') } }
  assert.deepEqual(await cascade(o, ctx), { pass: true, failed: null, confirmed: false }, 'a disagreement: unconfirmed, not failed')
  assert.ok(!engine.calls.some((c) => c[0] === 'find'), 'the subject plane the context holds is used, not found again')
  const o2 = newObject(route({ label: 'dog', intent: '', subject: true }), 0)
  o2.mask = o.mask
  o2.confidence = o.confidence
  const engine2 = fakeEngine({ compare: { iou: 0.9 }, depth: { boundary_alignment: 0.1 } })
  assert.deepEqual(await cascade(o2, { ...ctx, engine: engine2 }), { pass: false, failed: 'depth', confirmed: false })
})

test('a polygon mask skips the plane checks', async () => {
  const engine = fakeEngine({ finds: { face_part: { polygons: [{ points: [], rule: 'NonZero' }], confidence: { value: 0.95, measure: 'score' } } } })
  const o = await run(engine, target({ label: 'eyes', finder: 'face_part', prompt: 'eyes' }))
  assert.equal(o.status, 'unconfirmed')
  assert.deepEqual(o.checks.map((c) => c.result), ['pass', 'not_run', 'pass', 'not_run', 'not_run'])
})

test('a timeout fails the attempt as the engine check; the host cancelling stops everything', async () => {
  const slow = fakeEngine()
  slow.find = (how) => new Promise((_, reject) => how.signal.addEventListener('abort', () => reject(how.signal.reason)))
  const o = newObject(target({ label: 'sky', finder: 'sky', prompt: null }), 0)
  await findTarget(o, { engine: slow, timeoutMs: 20, signal: null })
  assert.equal(o.attempts[0].failed, 'engine')
  assert.match(o.attempts[0].error, /timed out after 20 ms/)
  const host = new AbortController()
  const o2 = newObject(target({ label: 'sky', finder: 'sky', prompt: null }), 0)
  const p = findTarget(o2, { engine: slow, timeoutMs: null, signal: host.signal })
  host.abort(new Error('the user moved on'))
  await assert.rejects(p, /the user moved on/)
})
