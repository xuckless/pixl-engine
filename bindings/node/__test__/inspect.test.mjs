// A plane beside the picture (E38): `inspect: { Beside }` returns the picture as
// the file and the plane as a second output of the same render.
import { test } from 'node:test'
import assert from 'node:assert/strict'
import { convertOf, engine, image } from './support.mjs'

test('Beside returns the picture and the plane', async () => {
  const lift = {
    exposure: 0.5, lift: { r: 0, g: 0, b: 0 }, gamma: { r: 1, g: 1, b: 1 }, gain: { r: 1, g: 1, b: 1 },
    contrast: 1, contrast_pivot: 0.18, saturation: 1, hue_shift: 0,
  }
  const key = { hue: { centre: 220, width: 80, softness: 30 }, saturation: null, luma: null, blur_radius: 0, invert: false }
  const grade = {
    layers: [{
      name: '', enabled: true, opacity: 1, mask: null,
      blend: { mode: 'Normal', space: 'LinearWorking' },
      stages: [{ space: 'LinearWorking', ops: [{ Qualifier: { key, correction: lift, smoothing: null } }] }],
    }],
  }
  const request = (inspect) => convertOf(image('test222.png'), 'Png', { grade, inspect })
  const plain = await engine.convert(request(null))
  const beside = await engine.convert(request({ Beside: { mask: { QualifierKey: { layer: 0, qualifier: 0 } }, depth: 'F32' } }))
  assert.deepEqual(beside.objects.file, plain.objects.file, 'the picture is the plain render')
  const extra = (r) => Object.keys(r.report.render.outputs).length
  assert.equal(extra(beside), extra(plain) + 1)
})
