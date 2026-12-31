'use strict'
// The project's tools against the real engine (the Node addon). Run by hand:
//
//   node bindings/agent/integration/project.js
//
// What must hold: an agent that knows only the tools builds a picture, a
// drawing, a page and a sound, each edit undoes exactly, a wrong wire is said,
// and a file it was not given is refused. No model is used.

const assert = require('node:assert/strict')
const path = require('node:path')
const root = path.resolve(__dirname, '../../..')
const pixl = require(path.join(root, 'bindings/node'))
const { run, applyToProject, renderProject } = require('..')

const uid = (n) => n.toString(16).padStart(32, '0')
const T0 = { ticks: 0, timescale: 1 }
const SDR = { headroom_nits: null, referred: 'Display', unbounded: false }
const PNG = { Png: { compression: 'Fast', filter: 'NoFilter' } }
const FILE = {
  encode: PNG,
  signal: { Sdr: { space: 'Srgb', intent: 'RelativeColorimetric', black_point_compensation: true, gamut: 'Clip' } },
  direct: null,
  depth: 'Eight',
  dither: 'None',
  alpha: false,
  metadata: { exif: false, icc: true, xmp: false, iptc: false },
  reset_exif_orientation: false,
}
const SVG = Buffer.from('<svg xmlns="http://www.w3.org/2000/svg" width="40" height="20"><rect x="4" y="4" width="20" height="8" fill="#ff0000"/></svg>')

const node = (n, name, kind, inputs = []) => ({ uid: uid(n), name, kind, curves: [], inputs: inputs.map(([port, from]) => ({ port, from: uid(from) })) })
const add = (n, index) => ({ AddNode: { node: n, index } })
const solid = (rgb, w = 40, h = 20) => ({ Solid: { rect: { x: 0, y: 0, width: w, height: h }, rgb, alpha: 1, colour: SDR } })

async function main() {
  const rate = 8000
  const tone = Float32Array.from({ length: rate }, (_, i) => 0.5 * Math.sin((2 * Math.PI * 440 * i) / rate))
  const { sound } = (await pixl.sound({ rate, channels: 1, start: T0 }, { samples: tone })).objects
  const ctx = {
    pixl,
    project: { graph: { nodes: [], outputs: [] }, resources: { 'audio_sources/tone': sound } },
    files: { 'logo.svg': { kind: 'svg', bytes: SVG, settings: { threads: 4, limits: null, resampler: 'Bilinear', fonts: { families: [], unknown: 'Refuse' } } } },
    settings: {
      host: { threads: 4, limits: null, placement: 'Cpu' },
      project: { longest: 64, file: FILE },
      compose: { document: { limits: null } },
      export: { formats: { PNG } },
    },
  }
  /** Run a tool that must succeed, and keep the project it answers. */
  const does = async (name, input) => {
    const a = await run(name, input, ctx)
    assert.equal(a.ok, true, `${name}: ${JSON.stringify(a.error)}`)
    if (a.project) ctx.project = a.project
    console.log(`${name}: ${a.summary}`)
    return a
  }
  const refused = async (name, input, code) => {
    const a = await run(name, input, ctx)
    assert.equal(a.ok, false, a.summary)
    assert.equal(a.error.code, code, a.error.message)
    console.log(`${name} refused: ${a.error.field}: ${a.error.message}`)
  }
  /** The first pixel's channels of a picture output, as the engine's floats. */
  const pixel = async (output, x, y) => {
    const { value, objects } = await renderProject(pixl, ctx.project, { ...ctx.settings.host }, { output, at: T0, span: 'Instant', roi: { x, y, width: 1, height: 1 }, scale: { num: 1, den: 1 }, file: null })
    return Array.from(objects[value.rgb])
  }

  await does('describe_project', {})
  await does('describe_kinds', { search: 'text' })
  await does('describe_kinds', { names: ['Composite'] })

  // A picture from two nodes, wired wrong and then right.
  const blend = { mode: 'Normal', space: 'LinearWorking' }
  const wrong = await does('edit_project', { edits: [
    add(node(1, 'ground', solid([0.2, 0.2, 0.2])), 0),
    add(node(2, 'light', solid([1, 1, 1])), 1),
    add(node(3, 'mix', { Composite: { blend, opacity: 0.5 } }, [['under', 1], ['top', 2]]), 2),
    { SetOutput: { name: 'page', from: uid(3) } },
  ] })
  assert.equal(wrong.warnings.length, 2, wrong.warnings.join('; '))
  const right = await does('edit_project', { edits: [{ Connect: { uid: uid(3), port: 'top', from: null } }, { Connect: { uid: uid(3), port: 'over', from: uid(2) } }] })
  assert.deepEqual(right.warnings, [])
  assert.ok((await pixel('page', 0, 0)).every((v) => Math.abs(v - 0.6) < 1e-6))

  // A value set, animated, and taken back exactly.
  const before = ctx.project
  const faded = await does('edit_project', { edits: [{ SetParam: { uid: uid(3), path: '/opacity', value: 0 } }, { SetCurve: { uid: uid(1), path: '/rgb/0', curve: { Constant: 0.9 } } }] })
  assert.ok(Math.abs((await pixel('page', 0, 0))[0] - 0.9) < 1e-6)
  ctx.project = (await applyToProject(pixl, ctx.project, faded.data.undo)).project
  assert.deepEqual(ctx.project.graph, before.graph)

  const seen = await does('render_output', { output: 'page', at: T0 })
  assert.equal(seen.preview.image.subarray(1, 4).toString(), 'PNG')
  await does('read_nodes', { uids: [uid(3)] })

  // A drawing the user gave, laid over the page.
  const drawn = await does('import_file', { file: 'logo.svg', name: 'logo' })
  await does('edit_project', { edits: [{ Connect: { uid: uid(3), port: 'over', from: drawn.data.outputs[0].from } }, { SetParam: { uid: uid(3), path: '/opacity', value: 1 } }] })
  const [red, green] = await pixel('page', 10, 8)
  assert.ok(red > 4 * green, `${red} ${green}`)
  assert.ok(Math.abs((await pixel('page', 35, 18))[0] - 0.2) < 1e-6)

  // A sound: −6 dB peak halved is −12.
  await does('edit_project', { edits: [
    add(node(20, 'tone', { AudioSource: { key: 'tone', window: null } }), 0),
    add(node(21, 'mix', { AudioMix: { channels: 1, rate, gains: [0.5] } }, [['inputs', 20]]), 1),
    { SetOutput: { name: 'sound', from: uid(21) } },
  ] })
  await refused('render_output', { output: 'sound', at: T0 }, 'InvalidInput')
  const heard = await does('render_output', { output: 'sound', at: T0, seconds: 0.5 })
  assert.ok(Math.abs(heard.data.channels[0].peak_db + 12) < 0.2, JSON.stringify(heard.data))

  const proposal = await does('export_output', { output: 'page', at: T0, format: 'PNG' })
  const { value, objects } = await renderProject(pixl, ctx.project, { ...ctx.settings.host }, proposal.data.request)
  assert.equal(objects[value.bytes].subarray(1, 4).toString(), 'PNG')

  await refused('import_file', { file: 'other.svg', name: 'x' }, 'NotFound')
  await refused('import_file', { file: 'logo.svg', name: 'logo' }, 'InvalidInput')
  await refused('render_output', { output: 'nothing', at: T0 }, 'NotFound')
  await refused('edit_project', { edits: [{ RemoveNode: { uid: uid(77) } }] }, 'InvalidRequest')
  console.log('ok')
}

main().catch((e) => {
  console.error(e)
  process.exit(1)
})
