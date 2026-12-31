// The GPU through the binding: a session is the caller's, a render says where
// it runs, and what does not belong together is refused.
import { test } from 'node:test'
import assert from 'node:assert/strict'
import { engine, node, refused, renderOf, SDR, solid, uid } from './support.mjs'

const spec = { backend: process.platform === 'darwin' ? 'Metal' : 'Vulkan', adapter: 'HighPerformance' }

test('a render on the GPU needs a session, and an addon without one says so', async () => {
  const { graph } = (await engine.graph({ graph: solid([0.5, 0.5, 0.5]) })).objects
  await assert.rejects(engine.render(renderOf(['picture'], { placement: 'Gpu' }), { graph }), refused('gpu'))
  if (!engine.hasGpu()) await assert.rejects(engine.gpu({ spec }), (e) => e.code === 'NotImplemented')
})

// CI's Linux containers have no device: there these run only where
// PIXL_GPU_REQUIRED says there is one, as tests/gpu.rs does.
const skip = !engine.hasGpu() || (process.platform === 'linux' && process.env.PIXL_GPU_REQUIRED === undefined)

test('a solid is the same on both devices', { skip }, async () => {
  const { report, objects } = await engine.gpu({ spec })
  assert.equal(report.backend, spec.backend)
  const { graph } = (await engine.graph({ graph: solid([0.25, 0.5, 0.75]) })).objects
  const on = async (placement, more) => (await engine.render(renderOf(['picture'], { placement }), { graph, ...more })).objects['outputs/picture/rgb']
  assert.deepEqual(await on('Gpu', objects), await on('Cpu', {}))
  await assert.rejects(on('Cpu', objects), refused('placement'))
  assert.equal((await engine.parity(renderOf(['picture'], { placement: 'Gpu' }), { graph, ...objects })).report.within, true)
})

test('a frame uploads once, a graph reads it on its session, and a closed one is refused', { skip }, async () => {
  const { gpu } = (await engine.gpu({ spec })).objects
  const pixels = Float32Array.from({ length: 4 * 2 * 3 }, (_, i) => i / 32)
  const samples = Buffer.from(pixels.buffer)
  const upload = (more) => engine.gpuFrame({ spec: { width: 4, height: 2, sample: 'F32', alpha: false, ...more } }, { gpu, samples })
  const { report, objects } = await upload()
  assert.equal(typeof report.upload_ms, 'number')
  await assert.rejects(upload({ width: 0 }), refused('gpu_frame.width'))
  await assert.rejects(upload({ width: 5 }), refused('pixels'))
  const { graph } = (await engine.graph({
    graph: { nodes: [node(1, { GpuFrameRead: { key: 'frame', colour: SDR } })], outputs: [{ name: 'picture', from: uid(1) }] },
  })).objects
  const on = (placement, more) => engine.render(renderOf(['picture'], { placement }), { graph, 'gpu_frames/frame': objects.frame, ...more })
  assert.deepEqual((await on('Gpu', { gpu })).objects['outputs/picture/rgb'], pixels)
  await assert.rejects(on('Cpu'), refused(`nodes[${uid(1)}].placement`))
  objects.frame.close()
  assert.equal(objects.frame.closed, true)
  await assert.rejects(on('Gpu', { gpu }), (e) => e.code === 'InvalidRequest')
  gpu.close()
  await assert.rejects(upload(), (e) => e.code === 'InvalidRequest')
})
