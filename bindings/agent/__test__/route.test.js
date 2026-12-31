'use strict'
const test = require('node:test')
const assert = require('node:assert/strict')
const { route, cleanLabel, CLASSES, FINDERS } = require('..')
const { phraseTargets } = require('../auto')

const r = (label, subject = false) => route({ label, intent: '', subject })
const pick = (t) => t && [t.finder, t.prompt, t.partner, t.partner_prompt, t.kind, t.fallback]

test('labels are cleaned before they are read', () => {
  assert.equal(cleanLabel('  Foreground_Tree   Foliage '), 'foreground tree foliage')
})

test("the router follows the 0.19 table", () => {
  // Stuff, B1's table: sky and water keep the phrase (the plane its partner),
  // vegetation keeps the plane (the phrase its partner).
  assert.deepEqual(pick(r('Overcast Sky')), ['text', 'overcast sky', 'sky', null, 'stuff', 'sky'])
  assert.deepEqual(pick(r('Background_Trees')), ['vegetation', null, 'text', 'background trees', 'stuff', 'text'])
  assert.deepEqual(pick(r('lake')), ['text', 'lake', 'water', null, 'stuff', 'water'])
  // A person's parts: the phrase kept, the plane its partner and fallback.
  assert.deepEqual(pick(r('her hair')), ['text', 'her hair', 'hair', null, 'thing', 'hair'])
  assert.deepEqual(pick(r('blue jacket')), ['text', 'blue jacket', 'clothes', null, 'thing', 'clothes'])
  // G1's gaps: an adjective of a class word, and a hyphenated garment.
  assert.equal(r('grassy bank').finder, 'vegetation')
  assert.equal(r('black t-shirt').partner, 'clothes')
  // Face parts go to Face Mesh's outlines.
  assert.deepEqual(pick(r('Eyes')), ['face_part', 'eyes', null, null, 'thing', null])
  assert.deepEqual(pick(r('eyebrows')), ['face_part', 'brows', null, null, 'thing', null])
  // The subject: the phrase, checked against the subject plane.
  assert.deepEqual(pick(r('red couch', true)), ['text', 'red couch', 'subject', null, 'thing', 'subject'])
  // A class word wins over being the subject: its plane is the better partner.
  assert.equal(r('Water Body', true).partner, 'water')
  // Anything else: the phrase alone, unconfirmed at best.
  assert.deepEqual(pick(r('man on the left')), ['text', 'man on the left', null, null, 'thing', null])
  // A tool's name is no thing.
  for (const label of ['main_subject', 'face_skin', 'exposure', 'global', 'Main Subject', 'subject', 'text']) assert.equal(r(label), null, label)
  for (const label of ['sky', 'water', 'hair', 'clothes', 'vegetation']) assert.ok(r(label), label)
})

test('every class names a finder that exists, of its kind', () => {
  for (const c of CLASSES) {
    const f = FINDERS.find((x) => x.id === c.plane)
    assert.ok(f, c.id)
    assert.equal(f.kind, c.kind, c.id)
    assert.ok(['plane', 'phrase'].includes(c.keep), c.id)
  }
})

test('typed phrases: code drops tools, repeats and the whole frame, never repairs', () => {
  const planes = [route({ label: 'sky', intent: '', subject: false })]
  const { targets, dropped } = phraseTargets(['duck', 'Duck', 'Sky', 'exposure', 'global'], planes)
  assert.deepEqual(targets.map((t) => t.label), ['duck'])
  assert.deepEqual(dropped.map((d) => d.label), ['Duck', 'Sky', 'exposure', 'global'])
})
