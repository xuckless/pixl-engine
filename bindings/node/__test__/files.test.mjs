// What a conversion does around its pixels: the caps, a master cache, the
// AVIF encoder's own fields, a repacked JPEG, and stopping.
import { after, test } from 'node:test'
import assert from 'node:assert/strict'
import { mkdtempSync, rmSync, statSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { cancelledAt, convertOf, engine, image, refused, renderOf, uid } from './support.mjs'

const jpeg = image('jpeg_test.jpeg')
const dir = mkdtempSync(join(tmpdir(), 'pixl-node-files-'))
after(() => rmSync(dir, { recursive: true, force: true }))
const small = (more) => convertOf(jpeg, 'Jpeg', { resize: { Exact: { width: 600, height: 400 } }, ...more })

test('a picture past the request\'s limits is refused as TooLarge, from its header', async () => {
  // The fixture is 6000 × 4000: one pixel short of its size is refused, the
  // size itself passes, and the refusal states both bounds.
  const pixels = 6000 * 4000
  await assert.rejects(engine.convert(small({ limits: { max_pixels: pixels - 1, max_side: 6000 } })), (err) => {
    assert.equal(err.code, 'TooLarge')
    const { field, ...bounds } = err.detail.TooLarge
    assert.match(field, /^nodes\[[0-9a-f]{32}\]$/)
    assert.deepEqual(bounds, { pixels, limit: pixels - 1, side: 6000, max_side: 6000 })
    return true
  })
  const { file } = (await engine.convert(small({ limits: { max_pixels: pixels, max_side: 6000 } }))).objects
  assert.equal(file.readUInt32BE(16), 600)
})

test('JPEG → JXL repack writes a smaller file and reports it', async () => {
  const out = join(dir, 'out.jxl')
  const request = convertOf(jpeg, 'Jpeg', {
    sink: { Path: out },
    pixel: { depth: null, channels: null },
    encode: { JxlJpegRepack: { effort: 7, threads: 4 } },
    metadata: { exif: true, icc: true, xmp: true, iptc: true },
  })
  const { report } = await engine.transcode(request)
  assert.equal(report.output_bytes, statSync(out).size)
  assert.ok(report.output_bytes < report.input_bytes)
  await assert.rejects(engine.convert(request), refused('encode'))
})

test('a render from a master cache is the original\'s, and another key\'s cache is refused as StaleCache', async () => {
  const cache = join(dir, 'pq.pxmc')
  // One request both ways: the render's, and the cache's cut to the fields
  // before the seam.
  const render = convertOf(image('pq_test.heic'), 'Heif', {
    pixel: { depth: 'Sixteen', channels: null },
    metadata: { exif: true, icc: true, xmp: true, iptc: true },
    color: {
      Master: { headroom: true, peak: 'Measured', ceiling: 'Peak', reach: 'Measured', look: 'Colorimetric', float: 'LinearPixlRgb', companion: null },
    },
  })
  await engine.convert({
    ...render,
    sink: { Path: cache },
    pixel: { depth: null, channels: null },
    encode: { MasterCache: { effort: 1, threads: 4 } },
  })
  const info = (await engine.probe({ source: { Path: cache } })).report
  assert.equal(info.input, 'MasterCache')
  assert.match(info.master_cache.source_sha256, /^[0-9a-f]{64}$/)

  const resuming = { ...render, source: { Path: cache }, input: 'MasterCache' }
  const [original, resumed] = [await engine.convert(render), await engine.convert(resuming)]
  assert.deepEqual(resumed.objects.file, original.objects.file)

  const other = await engine.graphFromConvert({ request: resuming, namespace: uid(9) })
  await assert.rejects(
    engine.render(renderOf(other.report.outputs), other.objects),
    refused('key', 'StaleCache'),
  )
})

test('an AVIF states its encoder threads, tuning and tiling, and a grid probes as one', async () => {
  const avif = (tiling, extra = {}) => ({
    Avif: {
      quality: 70,
      lossless: false,
      bit_depth: 8,
      chroma: 'Half',
      speed: 9,
      matrix: 'Bt601',
      gain_map: null,
      threads: 4,
      tune: 'Iq',
      tiling,
      ...extra,
    },
  })
  const out = join(dir, 'grid.avif')
  const { report } = await engine.convert(small({ sink: { Path: out }, encode: avif({ Grid: { tile: 256 } }) }))
  assert.deepEqual(report.written, { File: { path: out, bytes: statSync(out).size } })
  const info = (await engine.probe({ source: { Path: out } })).report
  assert.equal(info.width, 600)
  assert.equal(info.heif.codec, 'Av1')
  assert.deepEqual(info.heif.grid, { columns: 3, rows: 2, tile_width: 256, tile_height: 256 })
  assert.ok((await engine.convert(small({ encode: avif('Single') }))).objects.file.length > 0)

  // What the encoder does not take is refused by its field.
  for (const [encode, field] of [
    [avif('Single', { speed: 10 }), 'encode.speed'],
    [avif('Single', { threads: 0 }), 'encode.threads'],
    [avif({ Grid: { tile: 32 } }), 'encode.tiling.tile'],
  ]) await assert.rejects(engine.convert(small({ encode })), refused(field))
})

test('a signal that aborts mid-grade stops the call between operations', async () => {
  const space = { Encoded: { space: 'Srgb', intent: 'RelativeColorimetric', black_point_compensation: false } }
  const sharpen = { Sharpen: { amount: 0.01, radius: 3, detail: 0.5, masking: 0.5 } }
  const grade = {
    layers: [{
      name: 'slow', enabled: true, opacity: 1, mask: null,
      blend: { mode: 'Normal', space: 'LinearWorking' },
      stages: [{ space, ops: Array.from({ length: 1000 }, () => sharpen) }],
    }],
  }
  // The decode and the metadata are the first two steps; the grade is the
  // third and takes seconds, so an abort at two done lands inside it.
  const region = { x: 0, y: 0, width: 768, height: 768, margin: 0 }
  const [cancel, controller] = [engine.cancelToken(), new AbortController()]
  const watch = setInterval(() => cancel.progress.done === 2 && controller.abort(), 2)
  await assert.rejects(
    engine.convert(convertOf(jpeg, 'Jpeg', { grade, region }), { cancel }, { signal: controller.signal }),
    cancelledAt(/^grade$/),
  ).finally(() => clearInterval(watch))
})

test('a caller\'s token stops the call as a signal does, and one never cancelled changes nothing', async () => {
  const cancel = engine.cancelToken()
  assert.equal(cancel.cancelled, false)
  assert.deepEqual(cancel.progress, { done: 0, total: 0 })
  cancel.cancel()
  await assert.rejects(engine.convert(small(), { cancel }), cancelledAt(/^nodes\[/))
  await assert.rejects(engine.convert(small(), { cancel: {} }), TypeError)

  const plain = (await engine.convert(small())).objects.file
  const [fresh, { signal }] = [engine.cancelToken(), new AbortController()]
  assert.deepEqual((await engine.convert(small(), { cancel: fresh })).objects.file, plain)
  assert.deepEqual((await engine.convert(small(), {}, { signal })).objects.file, plain)
  // Every node is a step.
  assert.ok(fresh.progress.total > 0 && fresh.progress.done === fresh.progress.total, JSON.stringify(fresh.progress))
})
