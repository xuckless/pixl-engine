'use strict'
// The scene graph, built in code: one object per target, with what found it,
// its mask, its measurements and the checks it passed. What an agent is told
// about a mask (the `find` tool's answer) is read from this graph, never from
// raw model outputs.

const { finder: finderById } = require('./workers')

/**
 * A mask is a plane (`segment`'s 16-bit PNG, the frame's size or
 * `plane_longest`'s) or polygons (`faces`' outlines, fractions of the frame).
 */
function planeMask(png) {
  return { kind: 'plane', png }
}

function polygonMask(polygons) {
  return { kind: 'polygons', polygons }
}

/**
 * A new object for a target, before any finder ran. A routed target (route.js)
 * brings its kind, partner and fallback; a 0.19 plan's or a host's target
 * takes its finder's kind, no partner, and its finder's fallback.
 */
function newObject(target, index) {
  const f = finderById(target.finder)
  return {
    id: `t${index}`,
    label: target.label,
    finder: target.finder,
    prompt: target.prompt,
    box: target.box,
    ...(target.points ? { points: target.points } : {}),
    intent: target.intent,
    subject: target.subject,
    kind: target.kind || (f ? f.kind : 'thing'),
    partner: target.partner || null, // the independent finder the cascade's agreement compares with
    partner_prompt: target.partner_prompt || null,
    partner_found: null,
    fallback: target.fallback !== undefined ? target.fallback : undefined,
    route: target.route || null, // which rule of route.js chose the finders
    mask: null,
    bounds: null, // [x, y, width, height] as fractions of the frame
    found_by: null, // { finder, model, prompt, threshold }
    shape: null, // measure_mask's `shape`
    depth: null, // measure_mask's `depth` (median and IQR ratios, boundary alignment)
    confidence: null, // { value, measure }
    checks: [],
    status: 'pending', // pass | unconfirmed | flag
    attempts: [],
  }
}

/** The graph with nothing heavy in it: for a tool's answer and for logs. */
function summary(scene) {
  return {
    frame: scene.frame,
    objects: scene.objects.map((o) => ({
      label: o.label,
      intent: o.intent,
      status: o.status,
      kind: o.kind,
      area: o.shape ? o.shape.area_fraction : null,
      bounds: o.bounds,
      confidence: o.confidence,
      depth_median_ratio: o.depth ? o.depth.median_ratio : null,
      checks: o.checks.map((c) => ({ name: c.name, result: c.result })),
    })),
  }
}

module.exports = { planeMask, polygonMask, newObject, summary }
