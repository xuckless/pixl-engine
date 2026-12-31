// Measurements and suggestions: the calls that only compute, the nodes that
// read a picture, and each refusal by its field.
import { test } from 'node:test'
import assert from 'node:assert/strict'
import { convertOf, decodeOf, engine, image, measuredBy, node, refused, uid } from './support.mjs'

const jpeg = image('jpeg_test.jpeg')
const sum = (counts) => counts.reduce((s, v) => s + v, 0)

/** `ConvertRequest.measure`: the finished picture, in linear light. */
const measure = (more = {}) => ({
  at: 'Working',
  domain: 'Linear',
  bins: 64,
  percentiles: [1, 50, 99],
  clip_low: 0,
  clip_high: 1,
  hue_bins: 12,
  stride: 1,
  transparent: 'Include',
  noise: false,
  scopes: null,
  ...more,
})
const small = (more) => convertOf(jpeg, 'Jpeg', { resize: { Exact: { width: 600, height: 400 } }, ...more })

test('a conversion measures what it writes, sharpening included, and its scopes count every pixel (E76)', async () => {
  const sharpen = {
    space: { Encoded: { space: 'Srgb', intent: 'RelativeColorimetric', black_point_compensation: false } },
    sharpen: { amount: 1, radius: 1, detail: 0.5, masking: 0.3 },
  }
  const scopes = {
    waveform: { columns: 64, levels: 32, planes: 'LumaAndChannels' },
    vectorscope: { size: 32, matrix: 'Bt709', extent: 0.5 },
    chromaticity: { size: 32 },
  }
  const stats = async (request) => (await engine.convert(request)).report.render.outputs.measure.report
  const plain = await stats(small({ measure: measure({ noise: true, scopes }) }))
  assert.deepEqual([plain.width, plain.height, plain.pixels_measured], [600, 400, 600 * 400])
  assert.ok(plain.noise.luminance >= 0)
  assert.equal(plain.luma_histogram.counts.length, 64)
  assert.equal(plain.luma_percentiles.length, 3)
  const { waveform, vectorscope, chromaticity } = plain.scopes
  assert.equal(waveform.luma.length, 64 * 32)
  assert.deepEqual(waveform.channels.map((c) => c.length), Array(3).fill(64 * 32))
  assert.equal(vectorscope.counts.length, 32 * 32)
  assert.equal(sum(waveform.luma), 600 * 400)
  assert.equal(sum(waveform.channels[1]), 600 * 400)
  assert.equal(sum(vectorscope.counts) + vectorscope.outside, 600 * 400)
  assert.equal(sum(chromaticity.counts) + chromaticity.outside + chromaticity.undefined, 600 * 400)

  const sharp = await engine.convert(small({ measure: measure(), output_sharpen: sharpen }))
  assert.notDeepEqual(sharp.report.render.outputs.measure.report.luma_histogram, plain.luma_histogram)
  assert.notDeepEqual(sharp.objects.file, (await engine.convert(small({}))).objects.file)

  await assert.rejects(engine.convert(small({ measure: measure({ bins: 1 }) })), refused('measure.bins'))
  const wide = measure({ scopes: { ...scopes, waveform: { ...scopes.waveform, columns: 601 } } })
  await assert.rejects(
    engine.convert(small({ measure: wide })),
    (err) => err.code === 'InvalidRequest' && err.detail.InvalidRequest.field.endsWith('measure.scopes.waveform.columns'),
  )
})

test('suggestEncode states the settings a JPEG was written with, or that they are not to be had', async () => {
  const info = (await engine.probe({ source: { Path: jpeg } })).report
  try {
    assert.ok((await engine.suggestEncode({ info, threads: 4 })).report.Jpeg)
  } catch (err) {
    // The fixture's quantisation tables may not be a scaled Annex K set; the
    // engine then refuses by name rather than guessing.
    assert.equal(err.code, 'Unsupported')
  }
})

test('whiteBalanceFromPixel picks a balance and refuses a colour', async () => {
  const balance = async (rgb, space) => (await engine.whiteBalanceFromPixel({ rgb, space })).report
  // Grey in the working space is D65: the balance that keeps it grey.
  const wb = await balance({ r: 0.5, g: 0.5, b: 0.5 }, 'LinearWorking')
  assert.ok(Math.abs(wb.temperature_kelvin - 6504) < 5, JSON.stringify(wb))
  assert.ok(Math.abs(wb.tint) < 1e-3, JSON.stringify(wb))
  // A pixel sampled from an sRGB preview: warm light asks for a low kelvin.
  const warm = await balance(
    { r: 0.8, g: 0.6, b: 0.4 },
    { Encoded: { space: 'Srgb', intent: 'RelativeColorimetric', black_point_compensation: false } },
  )
  assert.ok(warm.temperature_kelvin < 4500, JSON.stringify(warm))
  await assert.rejects(balance({ r: 0, g: 0, b: 1 }, 'LinearWorking'), refused('rgb'))
})

test('readCameraProfile reads a DCP and refuses other bytes by field', async () => {
  // A little-endian IIRC file: UniqueCameraModel, ColorMatrix1 (identity,
  // SRATIONAL over 1), CalibrationIlluminant1 D65.
  const entries = [
    [50708, 2, Buffer.from('Test\0')],
    [50721, 10, Buffer.concat([1, 0, 0, 0, 1, 0, 0, 0, 1].map((v) => {
      const b = Buffer.alloc(8)
      b.writeInt32LE(v, 0)
      b.writeInt32LE(1, 4)
      return b
    }))],
    [50778, 3, Buffer.from([21, 0])],
  ]
  const head = Buffer.from('IIRC\x08\x00\x00\x00', 'latin1')
  const dir = Buffer.alloc(2 + 12 * entries.length + 4)
  dir.writeUInt16LE(entries.length, 0)
  const data = []
  let at = head.length + dir.length
  entries.forEach(([tag, kind, bytes], i) => {
    const o = 2 + 12 * i
    const size = { 2: 1, 3: 2, 10: 8 }[kind]
    dir.writeUInt16LE(tag, o)
    dir.writeUInt16LE(kind, o + 2)
    dir.writeUInt32LE(bytes.length / size, o + 4)
    if (bytes.length <= 4) {
      bytes.copy(dir, o + 8)
    } else {
      dir.writeUInt32LE(at, o + 8)
      data.push(bytes)
      at += bytes.length
    }
  })
  const profile = (await engine.readCameraProfile({}, { bytes: Buffer.concat([head, dir, ...data]) })).report
  assert.equal(profile.unique_camera_model, 'Test')
  assert.equal(profile.camera.illuminants[0].light, 'D65')
  assert.deepEqual(profile.hue_sat_maps, [])
  await assert.rejects(engine.readCameraProfile({}, { bytes: Buffer.from('not a profile') }), refused('bytes'))
})

test('lensFrame plans a correction without pixels and refuses by field', async () => {
  const geometry = { centre: { x: 0.5, y: 0.5 }, unit: 'HalfShorterSide' }
  const lens = {
    distortion: { model: { Poly3: { k1: 0.08 } }, geometry, amount: 1, scale: 1 },
    lateral_ca: null,
    vignetting: null,
    outside: 'Crop',
    resampler: 'Bilinear',
    flat_field: null,
  }
  const ask = { lens, width: 600, height: 400, threads: 2, limits: null }
  const { report } = await engine.lensFrame(ask)
  assert.equal(report.canvas_width, 600)
  assert.ok(report.frame.width < 600 && report.frame.height < 400, JSON.stringify(report.frame))
  assert.equal(report.outside_pixels, 0)
  await assert.rejects(engine.lensFrame({ ...ask, lens: { ...lens, outside: 'Refuse' } }), refused('lens.outside'))
})

test('framingCrop and uprightFromLines answer and refuse by field', async () => {
  const framing = {
    orientation: 'Normal',
    rotate_degrees: 4,
    rotate_resampler: 'Lanczos3',
    crop: null,
    transform: null,
    outside: 'Crop',
  }
  const frame = { width: 1200, height: 800 }
  const rect = (await engine.framingCrop({ framing, ...frame })).report
  assert.ok(rect.width < 1200 && rect.height < 800 && rect.x > 0, JSON.stringify(rect))
  await assert.rejects(engine.framingCrop({ framing: { ...framing, outside: null }, ...frame }), refused('framing.outside'))
  // Two lines converging upward: a camera looking up, straightened by a
  // positive vertical.
  const lines = [
    { from: { x: 0.3, y: 0.1 }, to: { x: 0.28, y: 0.9 } },
    { from: { x: 0.7, y: 0.1 }, to: { x: 0.72, y: 0.9 } },
  ]
  const t = (await engine.uprightFromLines({ lines, ...frame, focal: 1 })).report
  assert.ok(t.vertical > 0 && t.horizontal === 0, JSON.stringify(t))
  await assert.rejects(engine.uprightFromLines({ lines: [], ...frame, focal: 1 }), refused('lines'))
})

test('a photograph is measured for its colour fringes, a heal\'s source and its horizon', async () => {
  const photo = node(1, await decodeOf(jpeg, 'Jpeg'))
  const asked = (analysis) => measuredBy([photo, node(2, { ImageAnalysis: { analysis } }, { image: 1 })], 2)
  const of = (field) => refused(`nodes[${uid(2)}].${field}`)

  const fringes = (planes) => asked({
    LateralCa: { geometry: { centre: { x: 0.5, y: 0.5 }, unit: 'HalfDiagonal' }, model: 'Scale', planes },
  })
  const ca = (await fringes('Frame')).report
  assert.ok(ca.red_points > 0 && ca.lateral_ca.model.Scale, JSON.stringify(ca))
  assert.equal(ca.lateral_ca.planes, 'Frame')
  await assert.rejects(fringes('Camera'), of('planes'), 'a JPEG has no camera planes')

  const heal = (radius) => asked({
    HealSource: {
      shape: { Circle: { centre: { x: 0.5, y: 0.6 }, radius } },
      feather: { radius: 0.005, edge: 'Extend' },
      refine: null,
      score: 'Texture',
    },
  })
  const source = (await heal(0.03)).report
  assert.ok(source.candidates > 0 && source.ring_pixels > 0, JSON.stringify(source))
  assert.equal(source.frame_width, 6000)
  await assert.rejects(heal(0), of('shape.radius'))
  await assert.rejects(asked({ Upright: { mode: 'Level', focal: 0 } }), of('focal'))
})

test('masks are measured as planes, and refused by field', async () => {
  // A 40 × 30 frame: the mask a 10 × 10 square, the other mask the same
  // square moved one pixel right, depth a step at the square's edge.
  const [width, height] = [40, 30]
  const square = async (dx) => {
    const samples = Buffer.alloc(width * height * 4)
    for (let y = 10; y < 20; y++) for (let x = 10 + dx; x < 20 + dx; x++) samples[(y * width + x) * 4 + 3] = 255
    return (await engine.still(
      { width, height, channels: 4, depth: 'Eight', cicp: { primaries: 1, transfer: 13, matrix: 0, full_range: true } },
      { samples },
    )).objects.still
  }
  const [mask, moved] = [await square(0), await square(1)]
  const asked = (threshold) => measuredBy([
    node(1, { Still: { key: 'mask' } }),
    node(2, { Still: { key: 'moved' } }),
    node(3, { AlphaToPlane: {} }, { image: 1 }),
    node(4, { AlphaToPlane: {} }, { image: 2 }),
    node(5, {
      MaskMeasure: { threshold, compare: [0.5], boundary_tolerance: 1, depth: { edge_percentile: 90, edge_tolerance: 1 } },
    }, { mask: 3, compare: 4, depth: 3 }),
  ], 5, { 'stills/mask': mask, 'stills/moved': moved })
  const { report } = await asked(0.5)
  assert.equal(report.shape.pixels, 100)
  assert.equal(report.shape.components, 1)
  assert.equal(report.compare[0].iou, 90 / 110)
  assert.equal(report.compare[0].boundary_f, 1)
  assert.equal(report.depth.boundary_alignment, 1)
  await assert.rejects(asked(0), refused(`nodes[${uid(5)}].mask.threshold`))
})
