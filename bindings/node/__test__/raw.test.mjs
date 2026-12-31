// pixl_libraw — LibRaw and PIXL's shim, the shared library beside the addon —
// reached through the binding: a camera RAW probed and developed. ci.yml and
// release.yml run this file a second time after rebuilding the library from
// the sources shipped beside it and putting the rebuild in its place
// (scripts/rebuild-libraw.mjs): the shipped library is replaceable.
import { test } from 'node:test'
import assert from 'node:assert/strict'
import { cancelledAt, convertOf, engine, image, refused } from './support.mjs'

const cr2 = image('raw_test.CR2')
const develop = (resolution) => ({
  Develop: {
    scaling: true,
    demosaic: true,
    white_balance: true,
    calibrate: true,
    srgb_gamma: true,
    crop: 'Best',
    resolution,
    colour: 'Container',
    dng_opcodes: { list1: 'Apply', list2: 'Apply' },
  },
})
// A RAW file states no colour, so the caller states the develop's: sRGB.
const cell = convertOf(cr2, 'Raw', { raw: develop('Cell'), color: { Assign: { to: 'Srgb' } } })

test('a camera RAW is probed and developed through pixl_libraw', async () => {
  const info = (await engine.probe({ source: { Path: cr2 } })).report
  assert.equal(info.input, 'Raw')
  assert.ok(info.width > 6000 && info.height > 4000, `${info.width}×${info.height}`)
  const { file } = (await engine.convert(cell)).objects
  assert.equal(file.subarray(1, 4).toString(), 'PNG')
  // One pixel per 2 × 2 cell of the default crop: about half each side.
  const [w, h] = [file.readUInt32BE(16), file.readUInt32BE(20)]
  assert.ok(w > 2500 && w < 3200 && h > 1700 && h < 2100, `${w}×${h}`)
})

test('dngLensCorrection translates a DNG\'s OpcodeList3 and refuses what is not a DNG', async () => {
  const info = (await engine.probe({ source: { Path: cr2 } })).report
  const raw = develop('Full')
  await assert.rejects(engine.dngLensCorrection({ info, raw }), refused('source'))
  // The same record, stating a DNG's frame and a vignetting in OpcodeList3.
  const dng = {
    version: '1.4.0.0',
    compression: 'uncompressed',
    linear: false,
    floating_point: false,
    baseline_exposure: 0,
    has_forward_matrix: false,
    opcodes1: [],
    opcodes2: [],
    opcodes3: [3],
    opcode_list3: [
      {
        id: 3,
        name: 'FixVignetteRadial',
        version: '1.3.0.0',
        optional: false,
        preview_may_skip: false,
        params: { FixVignetteRadial: { k: [0.2, 0, 0, 0, 0], centre: [0.5, 0.5] } },
        problem: null,
      },
    ],
    geometry: {
      stored_width: 600,
      stored_height: 400,
      active_area: { x: 0, y: 0, width: 600, height: 400 },
      default_crop: null,
      cell: { size: 2, x: 0, y: 0 },
      plane_colours: [0, 1, 2],
      orientation: 1,
    },
  }
  const { lines, lens } = (await engine.dngLensCorrection({ info: { ...info, dng }, raw })).report
  assert.equal(lines.length, 1)
  assert.ok(lines[0].ran && lines[0].list === 3, JSON.stringify(lines))
  assert.equal(lens.vignetting.apply, 'Multiply')
  assert.equal(lens.vignetting.at, 'Source')
  assert.equal(lens.distortion, null)
  assert.equal(lens.outside, null)
})

test('a RAW develop counts its bands on the caller\'s token, and counting changes no byte (E68)', async () => {
  const cancel = engine.cancelToken()
  const seen = []
  const timer = setInterval(() => seen.push(cancel.progress), 1)
  let counted
  try {
    counted = await engine.convert(cell, { cancel })
  } finally {
    clearInterval(timer)
  }
  // Each node is a step too: the bands come on top of them.
  const { done, total } = cancel.progress
  assert.ok(total > counted.report.render.nodes.length && done === total, `${done} of ${total}`)
  for (const p of seen) assert.ok(p.done <= p.total, `${p.done} of ${p.total}`)
  assert.deepEqual(counted.objects.file, (await engine.convert(cell)).objects.file)
})

test('a signal aborted during a RAW decode cancels the caller\'s token and stops the call in decode (E6)', async () => {
  // The render lays out its nodes just before the first, the decode, starts.
  const cancel = engine.cancelToken()
  const controller = new AbortController()
  const timer = setInterval(() => cancel.progress.total > 0 && controller.abort(), 1)
  try {
    await assert.rejects(engine.convert(cell, { cancel }, { signal: controller.signal }), cancelledAt(/^decode$/))
  } finally {
    clearInterval(timer)
  }
  assert.equal(cancel.cancelled, true)
})
