'use strict'
// What the adapter keeps between calls: runs that succeeded, and plane files
// named by their content.
const test = require('node:test')
const assert = require('node:assert/strict')
const fs = require('node:fs')
const os = require('node:os')
const path = require('node:path')
const { engineAdapter } = require('../engine')
const { DEPTH } = require('../workers')

const adapter = (pixl, workdir) =>
  engineAdapter(pixl, { frame: {}, preview: { encode: { Png: {} } }, run: {}, planes: {}, refs: { [DEPTH.model]: {} }, sessions: {}, embeddings: {}, prompt: {}, concept: {}, measure: {}, overlay: {}, upright: null, workdir })

test('a failed segmenter run is not kept: the next call runs it again', async () => {
  let runs = 0
  const engine = adapter({
    graphFromConvert: async () => {
      throw new Error(`run ${++runs}`)
    },
  }, os.tmpdir())
  await assert.rejects(engine.depth(), /run 1/)
  await assert.rejects(engine.depth(), /run 2/)
})

test('two adapters on one workdir never take each other\'s plane file', () => {
  const workdir = fs.mkdtempSync(path.join(os.tmpdir(), 'pixl-agent-'))
  const planes = ['a', 'b'].map((bytes) => adapter({}, workdir).rasterRef({ png: Buffer.from(bytes) }).Png)
  assert.notEqual(planes[0], planes[1])
  assert.deepEqual(planes.map((p) => fs.readFileSync(p, 'utf8')), ['a', 'b'])
})
