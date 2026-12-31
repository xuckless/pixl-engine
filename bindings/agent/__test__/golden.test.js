'use strict'
// The human path does not regress: auto() and select() give 0.21's no-brain
// results on the same scenarios (golden/0.21.json, recorded at pixl-auto
// 0.21.0 before the brain left), less only what left with the brain — the
// ladder's skipped rephrase rung, the judge's not_run check, the proposal's
// brain, caption and describe fields (all null), and the scene's
// `frame.preview_mime`: the preview a brain looked at is no longer rendered.
// 0.22.0 (decision 47) also drops the edit fields, each of which 0.21 left
// empty without a brain (asserted below): the masks are the same.
const test = require('node:test')
const assert = require('node:assert/strict')
const { auto, select } = require('..')
const { AUTO, SELECT, comparable } = require('./golden/scenarios')
const golden = require('./golden/0.21.json')

const GONE = ['brain', 'describe', 'description', 'description_error']
const EMPTY = { edits: [], level: null, applied_offsets: [], proposed_feedback: [] }
function withoutBrainFields(proposal) {
  const kept = Object.fromEntries(Object.entries(proposal).filter(([k]) => !GONE.includes(k) && !(k in EMPTY)))
  const { frame, ...scene } = kept.scene
  return { ...kept, scene }
}

for (const [name, make] of Object.entries(AUTO)) {
  test(`auto() is 0.21's: ${name}`, async () => {
    const r = await auto(make())
    const was = golden.auto[name]
    assert.deepEqual(comparable({ proposal: r.proposal, plan: r.plan, dropped: r.dropped }), {
      proposal: withoutBrainFields(was.proposal),
      plan: { targets: was.plan.targets },
      dropped: was.dropped,
    })
    for (const k of GONE) assert.equal(was.proposal[k] ?? null, null, `0.21's ${k} was null without a brain`)
    for (const [k, v] of Object.entries(EMPTY)) assert.deepEqual(was.proposal[k], v, `0.21's ${k} was empty without a brain`)
    assert.deepEqual(was.plan.edits, [])
  })
}

for (const [name, make] of Object.entries(SELECT)) {
  test(`select() is 0.21's: ${name}`, async () => {
    assert.deepEqual(comparable(await select(make())), golden.select[name])
  })
}
