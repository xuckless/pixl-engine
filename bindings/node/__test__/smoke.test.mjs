// The compiled binding end to end: a file, a graph, an edit by UID, a stroke
// and a sound, each through the calls a host makes, and the refusals in their
// own words. Run after `napi build --platform` with `npm test`.
import { test } from 'node:test'
import assert from 'node:assert/strict'
import { mkdtempSync, readFileSync, rmSync, statSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { createRequire } from 'node:module'
import { convertOf, engine, image, refused, renderOf, solid, time, uid } from './support.mjs'

const jpeg = image('jpeg_test.jpeg')
const pkg = createRequire(import.meta.url)('../package.json')

test('the loaded addon is this package\'s release, and says which build it is', () => {
  const info = engine.buildInfo()
  assert.deepEqual([engine.engineVersion(), engine.bindingVersion(), info.engine, info.binding], Array(4).fill(pkg.version))
  assert.ok(info.commit === 'unknown' || /^[0-9a-f]{7,64}$/.test(info.commit), info.commit)
  assert.equal(info.kind, process.env.PIXL_RELEASE === '1' ? 'release' : 'development')
})

test('a file is the same attached as named, and never both', async () => {
  const named = await engine.probe({ source: { Path: jpeg } })
  const bytes = readFileSync(jpeg)
  const attached = await engine.probe({}, { source: bytes })
  assert.equal(named.report.input, 'Jpeg')
  assert.deepEqual([attached.report.width, attached.report.height], [named.report.width, named.report.height])
  await assert.rejects(engine.probe({ source: { Path: jpeg } }, { source: bytes }), refused('source'))
})

test('a converted file comes back as a Buffer, or on disk', async () => {
  const dir = mkdtempSync(join(tmpdir(), 'pixl-node-'))
  try {
    const { report, objects } = await engine.convert(convertOf(jpeg, 'Jpeg'))
    assert.equal(report.written.Bytes, 'file')
    assert.equal(objects.file.subarray(1, 4).toString(), 'PNG')
    const out = join(dir, 'out.png')
    await engine.convert(convertOf(jpeg, 'Jpeg', { sink: { Path: out } }))
    assert.deepEqual(readFileSync(out), objects.file)
    const never = join(dir, 'never.png')
    await assert.rejects(
      engine.convert(convertOf(jpeg, 'Jpeg', { sink: { Path: never } }), {}, { signal: AbortSignal.abort() }),
      (err) => err.code === 'Cancelled',
    )
    assert.throws(() => statSync(never), /ENOENT/)
  } finally {
    rmSync(dir, { recursive: true, force: true })
  }
})

test('errors name what is wrong', async () => {
  await assert.rejects(engine.convert(convertOf(jpeg, 'Png')), (err) => err instanceof engine.PixlError && err.code === 'FormatMismatch')
  await assert.rejects(engine.probe({ path: jpeg }), refused('request'))
  await assert.rejects(engine.call('nothing', {}), refused('call'))
  await assert.rejects(engine.probe({}, { file: Buffer.alloc(1) }), refused('file'))
  await assert.rejects(engine.probe({}, { source: [1, 2] }), TypeError)
  await assert.rejects(engine.probe({ source: { Path: jpeg } }, {}, { signal: {} }), TypeError)
})

test('an edit by UID changes the picture, and its undo gives it back', async () => {
  const { graph } = (await engine.graph({ graph: solid([0.25, 0.5, 0.75]) })).objects
  const pixel = async (graph) => {
    const { report, objects } = await engine.render(renderOf(['picture']), { graph })
    const { rect, rgb, alpha } = report.outputs.picture
    assert.deepEqual(rect, { x: 0, y: 0, width: 4, height: 2 })
    assert.equal(alpha, null)
    assert.equal(objects[rgb].length, 24)
    return Array.from(objects[rgb].subarray(0, 3))
  }
  assert.deepEqual(await pixel(graph), [0.25, 0.5, 0.75])
  const edits = [{ SetParam: { uid: uid(1), path: '/rgb', value: [1, 0.5, 0] } }]
  const edited = engine.callSync('apply_edits', { edits }, { graph })
  assert.deepEqual(await pixel(edited.objects.graph), [1, 0.5, 0])
  const undone = await engine.applyEdits({ edits: edited.report.undo }, { graph: edited.objects.graph })
  assert.deepEqual((await engine.graphJson({}, { graph: undone.objects.graph })).report, solid([0.25, 0.5, 0.75]))
})

test('a cache and a pool are the caller\'s, and a closed object is refused', async () => {
  const { graph } = (await engine.graph({ graph: solid([0.5, 0.5, 0.5]) })).objects
  const { cache } = (await engine.cache({ budget_bytes: 1 << 20 })).objects
  const { pool } = (await engine.pool({ workers: 2 })).objects
  const pooled = () => engine.render(renderOf(['picture'], { threads: 'Pool' }), { graph, cache, pool })
  assert.equal((await pooled()).report.nodes[0].cache_hit, false)
  assert.equal((await pooled()).report.nodes[0].cache_hit, true)
  await engine.cacheClear({}, { cache })
  assert.equal((await engine.cacheUsed({}, { cache })).report, 0)
  cache.close()
  await assert.rejects(pooled(), refused('cache'))
})

test('a live stroke becomes the node that paints the same picture', async () => {
  const paint = {
    canvas: [64, 64],
    colour: [1, 0, 0],
    strokes: { strokes: [] },
    pen: 'Unstated',
    dynamics: { seed: 1, size_jitter: 0, opacity_jitter: 0, scatter: 0 },
    tip: 'Round',
  }
  const threads = { Scoped: 2 }
  const { stroke } = (await engine.strokeBegin({ brush: { Paint: paint }, softness: 0.5, flow: 1, device: 'Cpu', threads, limits: null })).objects
  for (const x of [0.3, 0.5]) {
    const { report } = await engine.strokeStamp({ dabs: [{ x, y: 0.5, radius: 0.1, pressure: 1 }], pens: [], threads }, { stroke })
    assert.ok(report.dirty.width > 0)
  }
  const rect = { x: 0, y: 0, width: 64, height: 64 }
  const live = (await engine.strokeImage({ rect, threads }, { stroke })).objects
  const { kind } = (await engine.strokeFinish({}, { stroke })).report
  const { graph } = (await engine.graph({
    graph: { nodes: [{ uid: uid(1), name: 'paint', kind, curves: [], inputs: [] }], outputs: [{ name: 'picture', from: uid(1) }] },
  })).objects
  const drawn = (await engine.render(renderOf(['picture'], { roi: rect }), { graph })).objects
  assert.deepEqual(drawn['outputs/picture/rgb'], live['image/rgb'])
  assert.deepEqual(drawn['outputs/picture/alpha'], live['image/alpha'])
  await assert.rejects(engine.strokeStamp({ dabs: [], pens: [], threads }, { stroke }), refused('stroke'))
})

test('a sound survives FLAC, and plays as it bounces', async () => {
  // Every value is a whole number of 16-bit steps, so nothing rounds.
  const samples = Float32Array.from({ length: 4096 }, (_, i) => ((i * 37) % 2001 - 1000) / 32768)
  const { sound } = (await engine.sound({ rate: 48000, channels: 1, start: time(0) }, { samples })).objects
  const settings = { bits: 16, dither: 'None', over: 'Refuse', block: 1024, order: 8, seek_every: null, vendor: 'pixl', tags: [['TITLE', 'test']] }
  const { file } = (await engine.writeFlac({ settings }, { sound })).objects
  const back = await engine.readFlac({ range: null, max_samples: 4096 }, { file })
  assert.deepEqual(back.report.tags, [['TITLE', 'test']])
  assert.deepEqual((await engine.soundSamples({}, { sound: back.objects.sound })).objects.samples, samples)

  const { graph } = (await engine.graph({
    graph: {
      nodes: [{ uid: uid(1), name: 'clip', kind: { AudioSource: { key: 'clip', window: null } }, curves: [], inputs: [] }],
      outputs: [{ name: 'mix', from: uid(1) }],
    },
  })).objects
  const compiled = async () => (await engine.compileAudio(
    { output: 'mix', tempo: { changes: [{ beat: 0, bpm: 120 }] }, config: { rate: 48000, channels: 1, block: 128, max_samples: 1 << 20 } },
    { graph, 'audio_sources/clip': sound },
  )).objects.program
  const bounced = (await engine.bounce({ from: 0, frames: 4096 }, { program: await compiled() })).objects.sound
  assert.deepEqual((await engine.soundSamples({}, { sound: bounced })).objects.samples, samples)

  const player = new engine.AudioPlayer(await compiled())
  assert.equal(player.channels, 1)
  assert.deepEqual(player.process(256), new Float32Array(256), 'silent until it plays')
  player.play()
  const blocks = Array.from({ length: 16 }, () => Array.from(player.process(256))).flat()
  assert.deepEqual(Float32Array.from(blocks), samples)
  assert.equal(player.position, 4096)
  assert.throws(() => player.setLoop(10, 10), refused('end'))
})
