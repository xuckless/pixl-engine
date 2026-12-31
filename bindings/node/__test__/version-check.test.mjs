// The version guard lib.js runs at require time, without a mismatched addon:
// versionProblem is a pure function of what the addon and package.json say.
import { test } from 'node:test'
import assert from 'node:assert/strict'
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { createRequire } from 'node:module'

const require = createRequire(import.meta.url)
const { versionProblem } = require('../version-check.js')

const empty = mkdtempSync(join(tmpdir(), 'pixl-version-'))
const withLocal = mkdtempSync(join(tmpdir(), 'pixl-version-'))
writeFileSync(join(withLocal, 'pixl-engine.linux-x64-gnu.node'), '')
// Another platform's build is never loaded here, so it is not the cause.
writeFileSync(join(withLocal, 'pixl-engine.darwin-arm64.node'), '')
test.after(() => {
  rmSync(empty, { recursive: true, force: true })
  rmSync(withLocal, { recursive: true, force: true })
})

const check = (over) =>
  versionProblem({
    engine: '0.13.0',
    binding: '0.13.0',
    expected: '0.13.0',
    dir: empty,
    env: {},
    platform: 'linux-x64',
    ...over,
  })

test('matching versions load', () => {
  assert.equal(check({}), null)
})

test('an engine from another release is named, with both versions', () => {
  const p = check({ engine: '0.12.0' })
  assert.ok(p, 'refused')
  assert.match(p.message, /engine 0\.12\.0/)
  assert.match(p.message, /this package is 0\.13\.0/)
  assert.match(p.message, /reinstall dependencies/)
  assert.deepEqual(
    { expected: p.detail.expected, engine: p.detail.engine, binding: p.detail.binding },
    { expected: '0.13.0', engine: '0.12.0', binding: '0.13.0' },
  )
})

test('an addon from before bindingVersion existed is refused', () => {
  const p = check({ engine: '0.12.0', binding: null })
  assert.ok(p)
  assert.match(p.message, /built before bindingVersion existed/)
})

test('a binding that disagrees with its engine is refused even when the engine matches', () => {
  assert.ok(check({ binding: '0.12.9' }))
})

test('a stale local build beside lib.js is named as the likely cause', () => {
  const p = check({ engine: '0.12.0', dir: withLocal })
  assert.match(p.message, /pixl-engine\.linux-x64-gnu\.node/)
  assert.deepEqual(p.detail.local, ['pixl-engine.linux-x64-gnu.node'])
})

test('an override path is named as the likely cause', () => {
  const p = check({ engine: '0.12.0', env: { NAPI_RS_NATIVE_LIBRARY_PATH: '/tmp/x.node' } })
  assert.match(p.message, /NAPI_RS_NATIVE_LIBRARY_PATH points at \/tmp\/x\.node/)
})

test('PIXL_ALLOW_VERSION_MISMATCH=1 loads it anyway, and nothing else does', () => {
  assert.equal(check({ engine: '0.12.0', env: { PIXL_ALLOW_VERSION_MISMATCH: '1' } }), null)
  assert.ok(check({ engine: '0.12.0', env: { PIXL_ALLOW_VERSION_MISMATCH: 'true' } }))
})

test('a mismatched addon names the commit it was built from (E69)', () => {
  const p = check({ engine: '0.12.0', commit: 'df5af46' })
  assert.match(p.message, /commit df5af46/)
  assert.equal(p.detail.commit, 'df5af46')
  // An addon without buildInfo says nothing of a commit.
  const q = check({ engine: '0.12.0' })
  assert.doesNotMatch(q.message, /commit/)
  assert.equal(q.detail.commit, null)
})
