// Brush strokes as a mask (`MaskShape::Strokes`, E36) cross as JSON, and one
// that marks nothing is refused by its place.
import { test } from 'node:test'
import assert from 'node:assert/strict'
import { convertOf, engine, image, refused } from './support.mjs'

const masked = (strokes) => convertOf(image('test222.png'), 'Png', {
  grade: {
    layers: [{
      name: '', enabled: true, opacity: 1,
      mask: {
        components: [{
          shape: { Strokes: { strokes } }, mode: 'Add', opacity: 1, invert: false,
          feather: { radius: 0, edge: 'Extend' }, refine: null, smooth: 0, contrast: 0, shift: 0,
        }],
        edge: null, invert: false, space: null,
      },
      blend: { mode: 'Normal', space: 'LinearWorking' },
      stages: [{ space: 'LinearWorking', ops: [{ Tone: { highlights: -0.5, shadows: 0.3, whites: 0, blacks: 0, smoothing: null, base: null } }] }],
    }],
  },
})

test('brush strokes cross as JSON', async () => {
  const stroke = { dabs: [{ x: 0.3, y: 0.4, radius: 0.05, pressure: 0.5 }, { x: 0.4, y: 0.42, radius: 0.06, pressure: 1 }], softness: 0.5, flow: 0.8 }
  const { objects } = await engine.convert(masked([stroke]))
  const plain = await engine.convert({ ...masked([stroke]), grade: null })
  assert.notDeepEqual(objects.file, plain.objects.file)
  await assert.rejects(
    engine.convert(masked([{ dabs: [], softness: 0, flow: 1 }])),
    refused('grade.layers[0].mask.components[0].shape.Strokes.strokes[0].dabs'),
  )
})
