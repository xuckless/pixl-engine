'use strict'
// Run once at pixl-auto 0.21.0 (commit 4579948, before the brain left):
//   node __test__/golden/record-0.21.js "$PWD" > __test__/golden/0.21.json
// It calls 0.21's API (brain: null, judge: false, edits: 'none'), which pixl-agent no longer has.
// Records pixl-auto 0.21.0's no-brain auto() and select() on the scenarios.
const dir = process.argv[2]
const { auto, select } = require(dir)
const { AUTO, SELECT, comparable } = require(dir + '/__test__/golden/scenarios')
;(async () => {
  const out = { auto: {}, select: {} }
  for (const [name, make] of Object.entries(AUTO)) {
    const r = await auto({ ...make(), brain: null, judge: false, edits: 'none' })
    out.auto[name] = comparable({ proposal: r.proposal, plan: r.plan, dropped: r.dropped, plan_problems: r.plan_problems })
  }
  for (const [name, make] of Object.entries(SELECT)) out.select[name] = comparable(await select({ ...make(), brain: null, judge: false }))
  process.stdout.write(JSON.stringify(out, null, 1) + '\n')
})()
