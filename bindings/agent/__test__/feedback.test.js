'use strict'
const test = require('node:test')
const assert = require('node:assert/strict')
const { notesFor } = require('../feedback')

const scope = { scene: 'landscape', camera: 'X-T5' }

test('notes: those for this scope, the most specific first', () => {
  const notes = [
    { scope: { scene: null, camera: null }, text: 'a' },
    { scope: { scene: 'landscape', camera: 'X-T5' }, text: 'b' },
    { scope: { scene: 'portrait', camera: null }, text: 'c' },
    { scope: { scene: 'landscape', camera: null }, text: 'd' },
  ]
  assert.deepEqual(notesFor(notes, scope), ['b', 'd', 'a'])
})

