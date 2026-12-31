'use strict'
// The agent's catalogue names only what the engine has: every control is a
// field of the engine's own schema (manifest/engine.schema.json, generated
// from its types) and carries its hint (x-pixl, C2).
const test = require('node:test')
const assert = require('node:assert/strict')
const schema = require('../manifest/engine.schema.json')
const defs = schema.$defs

const { catalogue, OPS, GROUPS } = require('../controls')
const { check } = require('../schema-check')

/** The engine schema node for a grade control's field. */
function gradeField(c) {
  const branch = defs.GradeOp.oneOf.find((b) => b.required && b.required[0] === c.op)
  const body = branch.properties[c.op]
  let node = body.$ref ? defs[body.$ref.split('/').pop()] : body
  for (const part of c.path) {
    const p = node.properties[part]
    assert.ok(p, `${c.id}: ${c.op} has no field ${c.path.join('.')}`)
    node = p.$ref && c.path.indexOf(part) < c.path.length - 1 ? defs[p.$ref.split('/').pop()] : p
  }
  return node
}

test('every GradeOp variant has its place and its controls; every template is the engine type', () => {
  const variants = defs.GradeOp.oneOf.map((b) => b.required[0])
  assert.equal(variants.length, 37)
  const controls = catalogue()
  for (const v of variants) {
    assert.ok(OPS.some((e) => e.op === v), `${v} has no place in a stage`)
    assert.ok(controls.some((c) => c.op === v), `${v} has no control`)
  }
  for (const e of OPS.filter((x) => x.template)) {
    assert.deepEqual(check({ $ref: '#/$defs/GradeOp' }, { [e.op]: e.template }, schema), [], `${e.op} (${e.stage})'s template`)
  }
})

test('every control names an engine field and carries its hint; ids are unique', () => {
  const controls = catalogue()
  assert.equal(new Set(controls.map((c) => c.id)).size, controls.length)
  for (const c of controls) {
    assert.ok(GROUPS.includes(c.group), `${c.id}: group ${c.group}`)
    if (c.tool || c.whole_op) continue
    const node = gradeField(c)
    const hint = node['x-pixl']
    assert.ok(hint, `${c.id}: no x-pixl hint`)
    assert.deepEqual([c.unit, c.identity, c.typical, c.step], [hint.unit, hint.identity, hint.typical, hint.step], c.id)
  }
  for (const c of controls.filter((x) => x.kind === 'number' && !x.tool)) {
    assert.ok(c.typical || c.id === 'grain.seed', `${c.id}: a number with no typical range`)
  }
})
