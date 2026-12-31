'use strict'
// One target a host hands `select()`, or a tool hands the ladder: the user's
// word, a click, a box, a named plane. Checked by its schema, then by code
// (what a schema cannot say); a problem is refused by its field, never
// repaired. 0.19–0.21 checked a brain's whole plan with the same rules
// (plan-schema.js); the plan left with the brain (decision 45).

const { check } = require('./schema-check')
const { FINDERS, FACE_PARTS } = require('./workers')

const LIMITS = Object.freeze({ label: 40, prompt: 80, intent: 160 })

/** A target's schema: `{ label, finder, prompt, box, intent, subject }`. */
const TARGET_SCHEMA = Object.freeze({
  type: 'object',
  properties: {
    label: { type: 'string', minLength: 1, maxLength: LIMITS.label },
    finder: { enum: FINDERS.map((f) => f.id) },
    prompt: { type: ['string', 'null'], maxLength: LIMITS.prompt },
    // [x, y, width, height] as fractions of the frame.
    box: { type: ['array', 'null'], items: { type: 'number', minimum: 0, maximum: 1 }, minItems: 4, maxItems: 4 },
    // Clicks for the point finder: [x, y] each, fractions of the frame.
    points: { type: 'array', minItems: 1, maxItems: 16, items: { type: 'array', minItems: 2, maxItems: 2, items: { type: 'number', minimum: 0, maximum: 1 } } },
    intent: { type: 'string', maxLength: LIMITS.intent },
    // The photo's main subject: its mask is compared with the subject plane.
    subject: { type: 'boolean' },
  },
  required: ['label', 'finder', 'prompt', 'box', 'intent', 'subject'],
  additionalProperties: false,
})

/** Code's checks on one target (what its schema cannot say), at `path`. */
function targetProblems(t, path) {
  const problems = []
  if (t.label === 'global') problems.push({ path: `${path}/label`, message: '"global" names the whole frame, not a target' })
  if (t.finder === 'box' && !t.box) problems.push({ path: `${path}/box`, message: 'the box finder needs a box' })
  if (t.finder === 'point' && !t.points) problems.push({ path: `${path}/points`, message: 'the point finder needs points' })
  if (t.finder === 'text' && !t.prompt) problems.push({ path: `${path}/prompt`, message: 'the text finder needs a prompt' })
  if (t.finder === 'face_part' && !(t.prompt in FACE_PARTS)) {
    problems.push({ path: `${path}/prompt`, message: `the face_part finder needs one of ${Object.keys(FACE_PARTS).join(', ')}` })
  }
  // A box running off the frame is clamped by the ladder; an empty one is refused.
  if (t.box && (t.box[2] <= 0 || t.box[3] <= 0)) problems.push({ path: `${path}/box`, message: 'must be a non-empty box inside the frame' })
  return problems
}

/** Every problem with `target`, as `{ path, message }`; empty when it holds. */
function checkTarget(target) {
  const problems = check(TARGET_SCHEMA, target)
  if (problems.length) return problems
  return targetProblems(target, '')
}

module.exports = { checkTarget, TARGET_SCHEMA, LIMITS }
