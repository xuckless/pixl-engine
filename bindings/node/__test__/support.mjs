// What the binding's tests share: the engine, a graph of one solid, and the
// shapes of a request and a refusal.
import assert from 'node:assert/strict'
import { join, resolve } from 'node:path'
import { createRequire } from 'node:module'

export const engine = createRequire(import.meta.url)('../lib.js')
export const repo = resolve(import.meta.dirname, '../../..')
export const image = (name) => join(repo, 'tests/images', name)
export const time = (ticks, timescale = 1) => ({ ticks, timescale })
export const uid = (n) => n.toString(16).padStart(32, '0')
export const SDR = { headroom_nits: null, referred: 'Display', unbounded: false }

/** Asserts a `PixlError` of `code` that names `field`. */
export const refused = (field, code = 'InvalidRequest') => (err) => {
  assert.equal(err.code, code, err.message)
  assert.equal(err.detail[code].field, field)
  return true
}

/** Node 1, a 4 x 2 solid, as the output `picture`. */
export const solid = (rgb) => ({
  nodes: [{
    uid: uid(1),
    name: 'solid',
    kind: { Solid: { rect: { x: 0, y: 0, width: 4, height: 2 }, rgb, alpha: 1, colour: SDR } },
    curves: [],
    inputs: [],
  }],
  outputs: [{ name: 'picture', from: uid(1) }],
})

export const renderOf = (outputs, more = {}) => ({
  outputs,
  keep: [],
  at: time(0),
  span: 'Instant',
  roi: null,
  scale: { num: 1, den: 1 },
  placement: 'Cpu',
  threads: { Scoped: 2 },
  limits: null,
  ...more,
})

export const convertOf = (path, input, more = {}) => ({
  source: { Path: path },
  sink: 'Bytes',
  input,
  resize: 'None',
  resampler: 'Lanczos3',
  pixel: { depth: 'Eight', channels: null },
  encode: { Png: { compression: 'Fast', filter: 'NoFilter' } },
  metadata: { exif: false, icc: true, xmp: false, iptc: false },
  color: 'Preserve',
  dither: 'None',
  threads: 4,
  ...more,
})

/** Node `n` of `kind`, its ports fed by the nodes of `from`. */
export const node = (n, kind, from = {}) => ({
  uid: uid(n),
  name: Object.keys(kind)[0],
  kind,
  curves: [],
  inputs: Object.entries(from).map(([port, source]) => ({ port, from: uid(source) })),
})

/** The file at `path` as a node: its own colour, or sRGB where it states none. */
export async function decodeOf(path, input) {
  const { report } = await engine.probe({ source: { Path: path } })
  const colour = report.has_icc || report.has_cicp ? 'Embedded' : { Stated: { space: 'Srgb' } }
  return { DecodeFile: { source: { Path: path }, input, colour, gain_map: null, scale: 'Full' } }
}

/** What node `last` of `nodes` measures, and the objects beside it. */
export async function measuredBy(nodes, last, objects = {}, options = undefined) {
  const { graph } = (await engine.graph({ graph: { nodes, outputs: [{ name: 'found', from: uid(last) }] } })).objects
  const done = await engine.render(renderOf(['found'], { threads: { Scoped: 4 } }), { graph, ...objects }, options)
  return { report: done.report.outputs.found.report, objects: done.objects }
}

/** Asserts a `Cancelled` whose stage `stage` matches. */
export const cancelledAt = (stage) => (err) => {
  assert.equal(err.code, 'Cancelled', err.message)
  assert.match(err.detail.Cancelled.stage, stage)
  return true
}
