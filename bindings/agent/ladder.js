'use strict'
// The retry ladder, each rung once, in order:
//
//   0 find      the target's finder at its first threshold
//   1 threshold the same finder at the lower threshold
//   2 box       SAM on the target's box, when it has one (clamped to the frame)
//   3 fallback  the target's stated fallback (the route's, else the finder's
//               in workers.js), never one chosen here
//   4 flag      shown to the user as "uncertain"
//
// (0.19–0.21's rephrase rung, the brain's, left with Gemma: an agent
// rephrases by calling `find` again.) A rung that does not apply is recorded
// as skipped with its reason. Every attempt goes into `object.attempts`; the
// last passing one's mask is kept. Only the host's AbortSignal stops it.
//
// A mask that passes every check that ran is `pass` when something
// independent confirmed it (the cascade's agreement), else `unconfirmed`,
// and the ladder stops there: a later rung would be checked no better.

const { cascade } = require('./checks')
const { finder: finderById, THRESHOLDS } = require('./workers')

function withTimeout(ms, signal) {
  const controller = new AbortController()
  const timer = ms ? setTimeout(() => controller.abort(new Error(`timed out after ${ms} ms`)), ms) : null
  const onAbort = () => controller.abort(signal.reason)
  if (signal) {
    if (signal.aborted) controller.abort(signal.reason)
    else signal.addEventListener('abort', onAbort, { once: true })
  }
  return {
    signal: controller.signal,
    done() {
      if (timer) clearTimeout(timer)
      if (signal) signal.removeEventListener('abort', onAbort)
    },
  }
}

/**
 * A box as fractions of the frame, clamped to it: `[x, y, width, height]`, or
 * null when nothing of it is inside (the 2026-10-08 check: 9 of Gemma's boxes
 * ran off the frame, and the engine refuses one by `prompt.rect`).
 */
function clampBox(box) {
  const x0 = Math.min(Math.max(box[0], 0), 1)
  const y0 = Math.min(Math.max(box[1], 0), 1)
  const x1 = Math.min(Math.max(box[0] + box[2], 0), 1)
  const y1 = Math.min(Math.max(box[1] + box[3], 0), 1)
  return x1 > x0 && y1 > y0 ? [x0, y0, x1 - x0, y1 - y0] : null
}

/** `found` → 'pass' or 'unconfirmed'; a failure → false. */
async function attempt(object, ctx, rung, how) {
  const record = { rung, finder: how.finder, prompt: how.prompt, box: how.box, ...(how.points ? { points: how.points } : {}), threshold: how.threshold, result: null, failed: null, error: null }
  if (how.box) {
    const clamped = clampBox(how.box)
    if (clamped && clamped.some((v, i) => v !== how.box[i])) record.box_clamped_from = how.box
    record.box = clamped
    how = { ...how, box: clamped }
  }
  object.attempts.push(record)
  if (how.finder === 'box' && !how.box) {
    record.result = 'fail'
    record.failed = 'engine'
    record.error = 'the box lies outside the frame'
    return false
  }
  const t = withTimeout(ctx.timeoutMs, ctx.signal)
  try {
    const found = await ctx.engine.find({ ...how, signal: t.signal })
    object.mask = found.mask
    object.confidence = found.confidence
    object.bounds = found.bounds
    object.found_by = { finder: how.finder, model: found.model, prompt: how.prompt, threshold: how.threshold }
  } catch (e) {
    t.done()
    if (ctx.signal && ctx.signal.aborted) throw e // the host cancelled: stop everything
    record.result = 'fail'
    record.failed = 'engine'
    record.error = e && e.message ? e.message : String(e)
    record.missing_model = !!(e && e.code === 'MissingModel')
    object.checks = [{ name: 'engine', result: 'fail', detail: [record.error] }]
    return false
  }
  t.done()
  const verdict = await cascade(object, { ...ctx, threshold: how.threshold })
  record.result = verdict.pass ? (verdict.confirmed ? 'pass' : 'unconfirmed') : 'fail'
  record.failed = verdict.failed
  return verdict.pass ? record.result : false
}

/** Find `object`'s mask, climbing the ladder until a rung passes. */
async function findTarget(object, ctx) {
  const skip = (rung, reason) => object.attempts.push({ rung, result: 'skipped', reason })
  const first = finderById(object.finder)
  const [t0, t1] = THRESHOLDS[first.call]
  const base = { finder: object.finder, prompt: object.prompt, box: object.box, ...(object.points ? { points: object.points } : {}) }
  const last = () => object.attempts[object.attempts.length - 1]
  const done = (outcome) => {
    object.status = outcome
    return object
  }

  let r = await attempt(object, ctx, 'find', { ...base, threshold: t0 })
  if (r) return done(r)
  const engineFailed = () => last().failed === 'engine'

  if (t1 === null) skip('threshold', `${first.call} has no threshold to lower`)
  else if (engineFailed()) skip('threshold', 'the finder did not run')
  else if ((r = await attempt(object, ctx, 'threshold', { ...base, threshold: t1 }))) return done(r)

  if (!object.box) skip('box', 'the target has no box')
  else if (object.finder === 'box') skip('box', 'already the box finder')
  else {
    const [b0] = THRESHOLDS.segment_prompt
    if ((r = await attempt(object, ctx, 'box', { finder: 'box', prompt: null, box: object.box, threshold: b0 }))) return done(r)
  }

  const fallback = object.fallback !== undefined ? object.fallback : first.fallback
  if (!fallback) skip('fallback', `${object.finder} states no fallback`)
  else {
    const f = finderById(fallback)
    const [f0] = THRESHOLDS[f.call]
    // A phrase fallback reads the partner's phrase when it is the partner,
    // else the target's own (or its label).
    const prompt = f.call === 'segment_concept' ? (fallback === object.partner && object.partner_prompt) || object.prompt || object.label : null
    // The fallback found by the partner itself: the finder it stood in for
    // becomes the partner, so agreement still compares two finders.
    if (fallback === object.partner) {
      object.partner = object.finder
      object.partner_prompt = object.prompt
      object.partner_found = null
    }
    if ((r = await attempt(object, ctx, 'fallback', { finder: fallback, prompt, box: null, threshold: f0 }))) return done(r)
  }

  // The last mask that came back stays, for the host to show as uncertain;
  // the proposal holds back every edit on a flagged target.
  return done('flag')
}

module.exports = { findTarget, THRESHOLDS, clampBox }
