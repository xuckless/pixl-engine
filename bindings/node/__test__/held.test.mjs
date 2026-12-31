// A measurement held by the caller: a render keeps an output as it is, and
// the caller's cache answers with it in every later render until unpinned.
import { test } from 'node:test'
import assert from 'node:assert/strict'
import { engine, refused, renderOf, solid, uid } from './support.mjs'

test('a kept output pinned on a node is what later renders read', async () => {
  const graph = async (rgb) => (await engine.graph({ graph: solid(rgb) })).objects.graph
  const first = await engine.render(renderOf(['picture'], { keep: ['picture'] }), { graph: await graph([1, 0, 0]) })
  assert.equal(first.report.outputs.picture.type, 'Kept')
  const value = first.objects['outputs/picture']
  const { cache } = (await engine.cache({ budget_bytes: 1 << 20 })).objects
  await engine.cachePin({ node: uid(1) }, { cache, value })
  const green = await graph([0, 1, 0])
  const seen = async () => Array.from((await engine.render(renderOf(['picture']), { graph: green, cache })).objects['outputs/picture/rgb'].subarray(0, 3))
  assert.deepEqual(await seen(), [1, 0, 0])
  await engine.cacheUnpin({ node: uid(1) }, { cache })
  assert.deepEqual(await seen(), [0, 1, 0])
  await assert.rejects(engine.render(renderOf(['picture'], { keep: ['other'] }), { graph: green }), refused('keep'))
})
