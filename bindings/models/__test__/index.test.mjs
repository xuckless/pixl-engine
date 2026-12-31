// The manifest's resolver, without the models: a model directory named
// explicitly stands in for an installed package.
import { test } from 'node:test'
import assert from 'node:assert/strict'
import { existsSync, mkdtempSync, mkdirSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { createRequire } from 'node:module'

const require = createRequire(import.meta.url)
const models = require('../index.js')

const host = {
  runtime_library: '/opt/onnxruntime/libonnxruntime.dylib',
  provider: 'Cpu',
  session: { threads: 4, optimisation: 'All', deterministic: true, intra_op_spinning: false, cpu_arena: true, dimensions: [] },
}

test('the manifest lists the shipped models, each with its package, licence text and files', () => {
  const list = models.manifest()
  assert.ok(list.length >= 10)
  assert.ok(list.every((m) => m.ship))
  const retired = require('../roster.json').retired.map((m) => m.id)
  assert.ok(retired.length > 0 && !list.some((m) => retired.includes(m.id)), 'a retired model is not shipped')
  for (const m of list) {
    assert.equal(m.package, `@xuckless/pixl-model-${m.id}`)
    assert.ok(existsSync(join(models.dir, 'licences', m.licence.text)), m.id)
    assert.ok(m.files.length > 0 && m.files.every((f) => /^[0-9a-f]{64}$/.test(f.sha256)), m.id)
    assert.ok(m.files.reduce((n, f) => n + f.bytes, 0) < 252 * 1024 * 1024, `${m.id} fits the package cap`)
  }
})

test('ref fills every hole, and a missing host value is named', () => {
  const dir = mkdtempSync(join(tmpdir(), 'pixl-models-'))
  try {
    const up = models.ref('realesr-general-x4v3', host, { dir })
    assert.equal(up.model.Onnx.model_path, join(dir, 'realesr_general_x4v3.onnx'))
    assert.equal(up.model.Onnx.runtime_library, host.runtime_library)
    assert.equal(up.scale, 4)
    const drunet = models.ref('drunet-color', { ...host, noise: { Stated: { value: 0.03 } } }, { dir })
    assert.deepEqual(drunet.conditioning, [{ Channel: { value: { Stated: { value: 0.03 } } } }])
    assert.throws(
      () => models.ref('drunet-color', host, { dir }),
      (e) => e.code === 'MissingHostValue' && e.detail.key === 'noise',
    )
    assert.throws(
      () => models.ref('u2netp', { ...host, runtime_library: undefined }, { dir }),
      (e) => e.code === 'MissingHostValue' && e.detail.key === 'runtime_library',
    )
    const decoder = models.path('sam2-1-hiera-tiny', 'sam2.1_hiera_tiny.decoder.onnx', { dir })
    assert.equal(decoder, join(dir, 'sam2.1_hiera_tiny.decoder.onnx'))
  } finally {
    rmSync(dir, { recursive: true, force: true })
  }
})

test("pixl-enhance-v1's levels are the only host values it takes, and each fills its ref", () => {
  const dir = mkdtempSync(join(tmpdir(), 'pixl-models-'))
  try {
    const entry = models.manifest().find((m) => m.id === 'pixl-enhance-v1')
    assert.deepEqual(entry.levels.map((l) => l.level), [0, 1, 2])
    for (const l of entry.levels) {
      const e = models.ref('pixl-enhance-v1', { ...host, conditioning: l.conditioning, tiling: l.tiling }, { dir })
      assert.deepEqual(e.conditioning, l.conditioning)
      assert.deepEqual(e.tiling, l.tiling)
      assert.equal(e.conditioning.length, 2, `level ${l.level}`)
      assert.ok(l.tiling.Fixed.overlap * 4 <= Math.min(l.tiling.Fixed.width, l.tiling.Fixed.height), `level ${l.level}: the engine's overlap cap`)
    }
    assert.throws(
      () => models.ref('pixl-enhance-v1', { ...host, conditioning: entry.levels[1].conditioning }, { dir }),
      (e) => e.code === 'MissingHostValue' && e.detail.key === 'tiling',
    )
  } finally {
    rmSync(dir, { recursive: true, force: true })
  }
})

test('an installed package is found and held to the manifest version', () => {
  const root = mkdtempSync(join(tmpdir(), 'pixl-models-'))
  try {
    const pkgDir = join(root, 'node_modules', '@xuckless', 'pixl-model-u2netp')
    mkdirSync(pkgDir, { recursive: true })
    const version = models.manifest().find((m) => m.id === 'u2netp').version
    writeFileSync(join(pkgDir, 'package.json'), JSON.stringify({ name: '@xuckless/pixl-model-u2netp', version }))
    const paths = [root]
    assert.equal(models.path('u2netp', undefined, { paths }), join(pkgDir, 'u2netp.onnx'))
    writeFileSync(join(pkgDir, 'package.json'), JSON.stringify({ name: '@xuckless/pixl-model-u2netp', version: '9.9.9' }))
    assert.throws(() => models.path('u2netp', undefined, { paths }), (e) => e.code === 'ModelVersionMismatch')
    assert.throws(() => models.path('migan-512', undefined, { paths }), (e) => e.code === 'ModelNotInstalled')
    assert.throws(() => models.path('u2net', undefined, { paths }), (e) => e.code === 'UnknownModel')
    assert.throws(() => models.path('scunet-color-real', undefined, { paths }), (e) => e.code === 'UnknownModel')
    assert.throws(() => models.path('no-such-model'), (e) => e.code === 'UnknownModel')
    assert.throws(() => models.path('u2netp', 'other.onnx', { paths }), (e) => e.code === 'UnknownFile')
  } finally {
    rmSync(root, { recursive: true, force: true })
  }
})

test('the on-demand models are listed apart, with their size, licence texts and notice, and resolve only from a dir', () => {
  const list = models.onDemand()
  const ids = list.map((m) => m.id).sort()
  assert.deepEqual(ids, ['birefnet-lite', 'efficientsam3-ev-m', 'sam3'])
  assert.ok(!models.manifest().some((m) => ids.includes(m.id)), 'an on-demand model is not a package')
  for (const m of list) {
    assert.equal(m.ship, false, m.id)
    assert.ok(m.files.every((f) => /^[0-9a-f]{64}$/.test(f.sha256) && f.bytes > 0), m.id)
    assert.equal(m.bytes, m.files.reduce((n, f) => n + f.bytes, 0))
    const own = m.files.filter((f) => !f.support)
    // BiRefNet lite: onnx-community's file, byte-identical to the author's, at a commit (decision 47);
    // the host saves it under the entry's own name.
    if (m.id === 'birefnet-lite') assert.ok(own.every((f) => /^https:\/\/huggingface\.co\/onnx-community\/BiRefNet_lite-ONNX\/resolve\/[0-9a-f]{40}\//.test(f.hosted)), `${m.id}: hosted at a commit`)
    else {
      // PIXL's exports on Hugging Face, pinned to a commit.
      assert.ok(own.every((f) => /^https:\/\/huggingface\.co\/xuckless\/pixl-[a-z0-9-]+-onnx\/resolve\/[0-9a-f]{40}\//.test(f.hosted) && f.hosted.endsWith(`/${f.name}`)), `${m.id}: hosted at a commit`)
    }
    assert.ok(m.licence_texts.every((t) => existsSync(t.path)), m.id)
    assert.ok(m.notice.includes(m.files[0].sha256), m.id)
  }
  const sam3 = list.find((m) => m.id === 'sam3')
  assert.deepEqual(sam3.files.filter((f) => !f.support).map((f) => f.name), ['sam3_image_encoder_fp16.onnx', 'sam3_text_encoder_fp16.onnx', 'sam3_decoder.onnx'], 'the float16-storage encoders')
  assert.ok(sam3.files.some((f) => f.support && f.name === 'bpe_simple_vocab_16e6.txt.gz'), 'the tokenizer is a file to fetch')
  assert.ok(sam3.notice.includes('you shall provide a copy of this Agreement'), 'the SAM License clause, as written')
  assert.ok(list.find((m) => m.id === 'efficientsam3-ev-m').licence_texts.length === 2, 'the code licence too')
  assert.ok(!list.find((m) => m.id === 'birefnet-lite').notice.includes('SAM License'))

  assert.throws(() => models.path('birefnet-lite'), (e) => e.code === 'OnDemandModelNeedsDir' && e.detail.id === 'birefnet-lite')
  const dir = mkdtempSync(join(tmpdir(), 'pixl-models-'))
  try {
    const seg = models.ref('birefnet-lite', host, { dir })
    assert.equal(seg.model.Onnx.model_path, join(dir, 'birefnet_lite.onnx'))
    assert.equal(seg.outputs[0].quantity, 'Coverage')
  } finally {
    rmSync(dir, { recursive: true, force: true })
  }
})
