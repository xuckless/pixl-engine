'use strict'
// The two calls of the human path:
//
// - `auto()`: the targets are the named planes the photo holds, the subject
//   plane and the phrases the user typed; code routes each (route.js), finds
//   every target (the ladder and the cascade), and the result is a proposal
//   of masks. Nothing is applied.
// - `select()`: one target the user named (a word, a named mask, a click or a
//   box). The worker runs straight away, because the user has said what they
//   mean; the cascade still checks the mask.
//
// They give 0.19.2–0.21's no-brain results, mask for mask (__test__/golden):
// the brain left with Gemma (decision 45), and with it the naming, the
// caption, the brain's edits, its judge and the ladder's rephrase rung; the
// edits' proposal, its offsets and requestPatch left in 0.22.0 (decision 47).
// The agent path reaches the same finders through the `find` tool.
//
// Batching, concurrency and progress are the host's: one call is one photo.
// Models run one after another (the adapter's calls are awaited in turn), so
// at most one finder's model is busy at a time.

const { newObject } = require('./scene')
const { findTarget } = require('./ladder')
const { finder: finderById, THRESHOLDS } = require('./workers')
const { route, cleanLabel } = require('./route')
const { checkTarget } = require('./target')

/**
 * The named planes `auto()` offers, in this order: each a label the router
 * knows and the plane finder that says whether the photo holds it.
 */
const NAMED_PLANES = Object.freeze([
  { label: 'sky', finder: 'sky' },
  { label: 'vegetation', finder: 'vegetation' },
  { label: 'water', finder: 'water' },
  { label: 'hair', finder: 'hair' },
  { label: 'face', finder: 'face_skin' },
  { label: 'skin', finder: 'body_skin' },
  { label: 'clothes', finder: 'clothes' },
])

/**
 * A plane covering less of the frame than this (at its finder's first
 * threshold) is not in the photo, and is not offered: the 2026-10-10
 * control's rule.
 */
const PRESENT = 0.005

function needs(fn, args, keys) {
  for (const k of keys) if (args[k] === undefined) throw new TypeError(`${fn}: ${k} is required`)
}

/** How much of the frame `finder`'s plane covers at its first threshold. */
async function planeArea(engine, finder, signal) {
  const [t0] = THRESHOLDS.segment
  const found = await engine.find({ finder, prompt: null, box: null, threshold: t0, signal })
  const report = await engine.measure({ png: found.mask.png, threshold: t0, compare: [], depth: null })
  return report.shape.area_fraction
}

/**
 * How much of the frame each named plane and the subject plane cover, in
 * order: `{ label, finder, area }`, or `{ label, finder, error }` when its
 * model did not run.
 */
async function planeAreas(engine, signal) {
  const out = []
  for (const p of [...NAMED_PLANES, { label: 'subject', finder: 'subject' }]) {
    try {
      out.push({ ...p, area: await planeArea(engine, p.finder, signal) })
    } catch (e) {
      if (signal.aborted) throw e
      out.push({ ...p, error: e && e.message ? e.message : String(e) })
    }
  }
  return out
}

/**
 * The named planes the photo holds (each covering at least `PRESENT`), and
 * the subject plane when it holds one, as routed targets; a plane whose
 * model did not run is dropped with its reason.
 */
async function planeTargets(engine, signal) {
  const targets = []
  const dropped = []
  for (const p of await planeAreas(engine, signal)) {
    if (p.error !== undefined) dropped.push({ label: p.label, reason: `its plane did not run: ${p.error}` })
    else if (p.area < PRESENT) continue
    else if (p.finder === 'subject') {
      targets.push({
        label: 'subject', intent: 'the subject plane', subject: true, prompt: null, box: null,
        finder: 'subject', kind: 'thing', partner: null, partner_prompt: null, fallback: null, route: 'the subject plane',
      })
    } else targets.push(route({ label: p.label, intent: 'a named plane the photo holds', subject: false }))
  }
  return { targets, dropped }
}

/** The phrases routed after `targets`: one naming a tool, or repeating a target, is dropped. */
function phraseTargets(phrases, targets) {
  const added = []
  const dropped = []
  for (const phrase of phrases) {
    const routed = route({ label: phrase, intent: 'typed by the user', subject: false })
    const all = [...targets, ...added]
    if (!routed) dropped.push({ label: phrase, reason: 'names a tool, not a thing in the photo' })
    else if (all.some((t) => cleanLabel(t.label) === cleanLabel(phrase) || (t.route === routed.route && routed.route.startsWith('class ')))) {
      dropped.push({ label: phrase, reason: 'a repeat of a target already found' })
    } else added.push(routed)
  }
  return { targets: added, dropped }
}

/** Every object found with the ladder, after the planes the checks read. */
async function findAll(engine, targets, timeoutMs, signal) {
  const ctx = { engine, timeoutMs, signal }
  if (targets.some((t) => t.subject || t.partner === 'subject')) ctx.subjectPlane = await engine.subject(signal)
  ctx.depthPlane = await engine.depth(signal)
  const objects = targets.map((t, i) => newObject(t, i))
  for (const o of objects) await findTarget(o, ctx)
  return objects
}

/** The masks found, and which of them are flagged or unconfirmed, each with its reason. */
function proposalOf(objects) {
  const flags = objects
    .filter((o) => o.status === 'flag')
    .map((o) => ({ target: o.label, reason: 'uncertain: no rung of the ladder passed', failed: o.attempts.filter((a) => a.failed).map((a) => `${a.rung}: ${a.failed}`) }))
  const unconfirmed = objects
    .filter((o) => o.status === 'unconfirmed')
    .map((o) => ({ target: o.label, reason: (o.checks.find((c) => c.name === 'agreement') || {}).reason || 'nothing independent agreed with its mask' }))
  return { scene: { objects }, flags, unconfirmed }
}

/**
 * Auto for one photo.
 *
 * - `engine`: an adapter (engineAdapter or the host's own).
 * - `phrases`: what the user typed to find (`string[]`, maybe empty), each
 *   routed as a name is.
 * - `find_timeout_ms`: each finder attempt's budget (null for none); `signal`:
 *   an AbortSignal that stops the whole call.
 *
 * Resolves `{ proposal, plan, dropped }`: `proposal` is the masks
 * (`{ scene, flags, unconfirmed }`), `plan.targets` what was looked for, and
 * `dropped` the targets set aside, each with its reason (a name of a tool, a
 * repeat, a plane whose model did not run), which never fails the photo.
 */
async function auto(args) {
  needs('auto', args, ['engine', 'phrases', 'find_timeout_ms'])
  if (!Array.isArray(args.phrases) || !args.phrases.every((p) => typeof p === 'string' && p.trim())) {
    throw new TypeError('auto: phrases must be an array of non-empty strings (empty for none)')
  }
  const { engine } = args
  const signal = args.signal || new AbortController().signal
  const planes = await planeTargets(engine, signal)
  const phrases = phraseTargets(args.phrases, planes.targets)
  const targets = [...planes.targets, ...phrases.targets]
  const objects = await findAll(engine, targets, args.find_timeout_ms, args.signal || null)
  return { proposal: proposalOf(objects), plan: { targets }, dropped: [...planes.dropped, ...phrases.dropped] }
}

/**
 * One target the user asked for: `target` is `{ label, finder, prompt, box,
 * intent, subject }` (`checkTarget`; a malformed one is a TypeError naming the
 * field), or a routed one (`route()`), which also brings its partner, kind and
 * fallback. A box running off the frame is clamped. Resolves the scene
 * object: passed, unconfirmed or flagged.
 */
async function select(args) {
  needs('select', args, ['engine', 'target', 'find_timeout_ms'])
  const { engine, target } = args
  if (!finderById(target.finder)) throw new TypeError(`select: no finder ${target.finder}`)
  const plain = { label: target.label, finder: target.finder, prompt: target.prompt, box: target.box, ...(target.points ? { points: target.points } : {}), intent: target.intent, subject: target.subject }
  const problems = checkTarget(plain)
  if (problems.length) throw new TypeError(`select: target${problems[0].path} ${problems[0].message}`)
  const [object] = await findAll(engine, [target], args.find_timeout_ms, args.signal || null)
  return object
}

module.exports = { auto, select, NAMED_PLANES, PRESENT, findAll, planeAreas, planeTargets, phraseTargets }
