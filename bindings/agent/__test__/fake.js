'use strict'
// A fake engine adapter for the orchestration tests: each finder answers as the
// test says, measure_mask answers from a table, and every call is recorded.

const { planeMask, polygonMask } = require('../scene')

const goodShape = { pixels: 1000, area_fraction: 0.2, components: 1, largest_share: 1, holes: 0, hole_pixels: 0, bounds_normalised: { x: 0, y: 0, width: 1, height: 0.4 } }

function fakeEngine({ finds = {}, shapes = {}, compare = null, depth = null, tilt = null, subject = null } = {}) {
  const calls = []
  return {
    calls,
    async preview() {
      calls.push(['preview'])
      return { image: Buffer.from('preview'), mime: 'image/png' }
    },
    async find(how) {
      calls.push(['find', how.finder, how.prompt, how.threshold])
      const answer = finds[`${how.finder}@${how.threshold}`] || finds[how.finder]
      if (!answer) throw new Error(`no model for ${how.finder}`)
      if (answer instanceof Error) throw answer
      const mask = answer.polygons ? polygonMask(answer.polygons) : planeMask(Buffer.from(`${how.finder}@${how.threshold}`))
      return { mask, confidence: answer.confidence === undefined ? { value: 0.9, measure: 'certainty' } : answer.confidence, bounds: null, model: how.finder }
    },
    async measure({ png, threshold }) {
      calls.push(['measure', png.toString(), threshold])
      const shape = shapes[png.toString()] || goodShape
      return { width: 10, height: 10, shape, compare: compare ? [compare] : [], depth }
    },
    async overlay() {
      calls.push(['overlay'])
      return { image: Buffer.from('overlay'), mime: 'image/png' }
    },
    async subject() {
      return subject
    },
    async depth() {
      return depth ? { png: Buffer.from('depth') } : null
    },
    async tilt() {
      return tilt
    },
  }
}

module.exports = { fakeEngine, goodShape }
