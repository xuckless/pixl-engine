'use strict'
// The check cascade, cheapest first. The first failure ends it for that object;
// the ladder (ladder.js) decides what to try next.
//
//   1 engine     the finder ran: no engine error, no timeout, a mask came back
//   2 shape      measure_mask: area, components, largest share, holes
//   3 confidence the model's own: a plane's certainty, SAM's predicted IoU, a score
//   4 agreement  IoU against a second, independent finder's mask (the route's
//                partner; the subject plane for the photo's subject)
//   5 depth      the mask's edge where depth changes, when a depth plane was given
//
// The brain's judge (0.19–0.21's sixth check) left with Gemma (decision 45):
// an agent that wants a second look reads the overlay `find` answers with
// and calls `find` again with other words.
//
// A check that cannot run says `not_run` and why (no partner, no depth plane, a
// polygon mask, no bar for the kind); it is never counted as a pass. A mask
// whose every check that ran passed, but that nothing independent confirmed
// (agreement `not_run`), is `unconfirmed`, not `pass`.
//
// **A failed agreement is not a failure**: two
// masks that disagree cannot say which is wrong, so the check is recorded as
// `fail`, the rest of the cascade runs, and the mask ends `unconfirmed` (shown
// as a suggestion, its edits held). The ladder climbs only on a real failure:
// engine, shape, confidence, depth.
//
// **The bars are per kind** ('stuff': sky, grass, water; 'thing': one object),
// measured by Pass 115's B1 on 300 COCO-Stuff val2017 images (977 finder
// outputs; DINOv2, U²-Netp and SAM 3), by a principle written before they were
// set: an output is good when its IoU against the truth is >= 0.7;
//   - the filters (confidence: certainty, score; agreement) are the 5th
//     percentile of the good outputs' values (agreement: of the two finders'
//     IoU where both are good). These are the checks that separate good masks
//     from bad;
//   - the guards (area, components, largest share, holes, depth edge) are the
//     1st (a >= bar) or 99th (a <= bar) percentile: they catch a broken mask,
//     they do not grade one.
// With these bars, 86.7% (stuff) and 89.5% (thing) of good outputs are not
// flagged, against 37.4% and 65.4% of bad ones (IoU < 0.5); 63.8% and 50.6% of
// good outputs `pass`, against 0.9% and 3.8% of bad ones: most good masks that
// stay unconfirmed had a partner that was itself wrong.
// SAM 2.1's predicted IoU was not measured (B1 ran no box finder): 0.7 stays
// provisional.

const { finder: finderById, THRESHOLDS } = require('./workers')

const BARS = Object.freeze({
  thing: Object.freeze({
    // area.min is 0.19's guard, not B1's: B1's 1st percentile (0.0111) came
    // from the largest object per COCO image only, and refused the small
    // things a user types (G1: a car at 0.6% of the frame, glasses, a phone,
    // chairs, a flag). A guard catches a broken mask, not a small object.
    area: { min: 0.0005, max: 0.7104 }, // of the frame
    components: 20,
    largest_share: 0.5204,
    hole_share: 0.2434, // hole pixels over selected pixels
    certainty: 0.6299, // a plane's pixels >= 0.9 over its pixels >= the threshold
    predicted_iou: 0.7, // SAM's own: unmeasured
    // B1's, with the same bias (the largest object per image): a small
    // thing's honest score is often lower. Rederiving it from every instance
    // is deferred until after 0.20.0's models.
    score: 0.8324, // a concept instance's or a face's
    agreement: 0.7461, // IoU with the partner's mask
    boundary_alignment: 0.1284,
  }),
  stuff: Object.freeze({
    area: { min: 0.0102, max: 0.9566 },
    components: 44,
    largest_share: 0.3939,
    hole_share: 0.2011,
    certainty: 0.3039,
    predicted_iou: 0.7,
    score: 0.5889,
    agreement: 0.7541,
    boundary_alignment: 0.0093,
  }),
})

const result = (name, outcome, extra = {}) => ({ name, result: outcome, ...extra })

/** The bars for an object's kind (a finder's, or the route's). */
function barsFor(object) {
  const kind = object.kind || 'thing'
  const bars = BARS[kind]
  if (!bars) throw new TypeError(`no bars for the kind ${kind}`)
  return bars
}

function shapeCheck(shape, bars = BARS.thing) {
  const problems = []
  if (shape.area_fraction < bars.area.min) problems.push(`area ${shape.area_fraction.toFixed(4)} < ${bars.area.min}`)
  if (shape.area_fraction > bars.area.max) problems.push(`area ${shape.area_fraction.toFixed(4)} > ${bars.area.max}`)
  if (bars.components !== null && shape.components > bars.components) problems.push(`${shape.components} components > ${bars.components}`)
  if (bars.largest_share !== null && shape.largest_share !== null && shape.largest_share < bars.largest_share) problems.push(`largest share ${shape.largest_share.toFixed(3)} < ${bars.largest_share}`)
  const holeShare = shape.pixels ? shape.hole_pixels / shape.pixels : 0
  if (bars.hole_share !== null && holeShare > bars.hole_share) problems.push(`hole share ${holeShare.toFixed(3)} > ${bars.hole_share}`)
  return problems
}

function confidenceBar(measure, bars = BARS.thing) {
  return { certainty: bars.certainty, predicted_iou: bars.predicted_iou, score: bars.score }[measure]
}

/**
 * The partner's mask for `object`, found once per object and kept on it
 * (`object.partner_found`): the subject plane the context already holds for
 * the `subject` partner, else the partner finder at its first threshold.
 * `{ mask, threshold }`, or `{ error }` when it could not be found.
 */
async function partnerMask(object, ctx) {
  if (object.partner_found) return object.partner_found
  let found
  if (object.partner === 'subject' && ctx.subjectPlane) found = { mask: { kind: 'plane', png: ctx.subjectPlane.png }, threshold: ctx.subjectPlane.threshold }
  else {
    const threshold = THRESHOLDS[finderById(object.partner).call][0]
    try {
      const r = await ctx.engine.find({ finder: object.partner, prompt: object.partner_prompt, box: null, threshold, signal: ctx.signal || undefined })
      found = { mask: r.mask, threshold, model: r.model }
    } catch (e) {
      if (ctx.signal && ctx.signal.aborted) throw e
      found = { error: e && e.message ? e.message : String(e) }
    }
  }
  object.partner_found = found
  return found
}

/**
 * Run the cascade on `object` (its mask already found). `ctx` gives the engine
 * adapter, the subject and depth planes when there are any, and the threshold
 * the mask was found at. Fills `object.checks`, `shape`, `depth`; returns
 * `{ pass, failed, confirmed }`: `confirmed` is whether the agreement passed
 * (nothing else independent is left).
 */
async function cascade(object, ctx) {
  const { engine, threshold } = ctx
  const bars = barsFor(object)
  const checks = []
  let confirmed = false
  let disagreed = false
  const done = (failed) => {
    object.checks = checks
    return { pass: failed === null, failed, confirmed: failed === null && confirmed && !disagreed }
  }

  checks.push(result('engine', 'pass'))

  const plane = object.mask.kind === 'plane'
  if (plane) {
    const report = await engine.measure({ png: object.mask.png, threshold, compare: [], depth: ctx.depthPlane || null })
    object.shape = report.shape
    object.depth = report.depth
    if (report.shape.bounds_normalised) {
      const b = report.shape.bounds_normalised
      object.bounds = [b.x, b.y, b.width, b.height]
    }
    const problems = shapeCheck(report.shape, bars)
    checks.push(result('shape', problems.length ? 'fail' : 'pass', { detail: problems }))
    if (problems.length) return done('shape')

    const c = object.confidence
    if (!c) checks.push(result('confidence', 'not_run', { reason: 'the finder gives no confidence' }))
    else {
      const bar = confidenceBar(c.measure, bars)
      const ok = c.value >= bar
      checks.push(result('confidence', ok ? 'pass' : 'fail', { value: c.value, bar, measure: c.measure }))
      if (!ok) return done('confidence')
    }

    if (!object.partner) checks.push(result('agreement', 'not_run', { reason: 'no independent finder for this target' }))
    else if (object.partner === object.found_by?.finder) checks.push(result('agreement', 'not_run', { reason: 'the partner found this mask itself' }))
    else {
      const other = await partnerMask(object, ctx)
      if (other.error) checks.push(result('agreement', 'not_run', { reason: `the partner ${object.partner} found nothing: ${other.error}` }))
      else if (other.mask.kind !== 'plane') checks.push(result('agreement', 'not_run', { reason: 'the partner gave polygons' }))
      else {
        const r = await engine.measure({ png: object.mask.png, threshold, compare: [{ png: other.mask.png, threshold: other.threshold }], depth: null })
        const iou = r.compare[0].iou
        const ok = iou !== null && iou >= bars.agreement
        // A disagreement cannot say which mask is wrong: recorded, never a failure.
        const reason = ok ? undefined : `the partner ${object.partner} disagreed: IoU ${iou === null ? 'none' : iou.toFixed(3)} < ${bars.agreement}`
        checks.push(result('agreement', ok ? 'pass' : 'fail', { value: iou, bar: bars.agreement, partner: object.partner, ...(reason ? { reason } : {}) }))
        if (ok) confirmed = true
        else disagreed = true
      }
    }

    if (bars.boundary_alignment === null) checks.push(result('depth', 'not_run', { reason: `no depth bar for ${object.kind || 'thing'}: its edges are not depth edges` }))
    else if (!report.depth) checks.push(result('depth', 'not_run', { reason: 'no depth plane given' }))
    else {
      const a = report.depth.boundary_alignment
      const ok = a !== null && a >= bars.boundary_alignment
      checks.push(result('depth', ok ? 'pass' : 'fail', { value: a, bar: bars.boundary_alignment }))
      if (!ok) return done('depth')
    }
  } else {
    checks.push(result('shape', 'not_run', { reason: 'a polygon mask' }))
    const c = object.confidence
    const ok = !c || c.value >= confidenceBar(c.measure, bars)
    checks.push(c ? result('confidence', ok ? 'pass' : 'fail', { value: c.value, bar: confidenceBar(c.measure, bars), measure: c.measure }) : result('confidence', 'not_run', { reason: 'the finder gives no confidence' }))
    if (!ok) return done('confidence')
    checks.push(result('agreement', 'not_run', { reason: 'a polygon mask' }))
    checks.push(result('depth', 'not_run', { reason: 'a polygon mask' }))
  }

  return done(null)
}

module.exports = { BARS, cascade, shapeCheck, barsFor }
