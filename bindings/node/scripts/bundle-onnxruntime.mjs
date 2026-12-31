#!/usr/bin/env node
// Put the ONNX Runtime a target ships with beside its .node: the library, its
// licence texts, and `onnxruntime.json` — the record `runtimeLibraryPath()` and
// `bundledRuntime()` read. Every archive and every file taken out of it is held
// to the SHA-256 pinned in ci/onnxruntime.json.
//
//   node scripts/bundle-onnxruntime.mjs --target <rust target> --out <dir> [--cache <dir>]
//
// The engine never picks a runtime: the host passes this path (or another) as
// `ModelRef::runtime_library`. The package just carries one per platform.

import { mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { dirname, join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { download, extract } from '../../../ci/pinned.mjs'

const args = Object.fromEntries(
  process.argv.slice(2).map((a, i, all) => (a.startsWith('--') ? [a.slice(2), all[i + 1]] : [])).filter((x) => x.length),
)
const root = resolve(dirname(fileURLToPath(import.meta.url)), '../../..')
const pins = JSON.parse(readFileSync(join(root, 'ci/onnxruntime.json'), 'utf8'))
const target = args.target
const pin = pins.targets[target]
if (!pin) throw new Error(`ci/onnxruntime.json pins no runtime for ${target}; it has ${Object.keys(pins.targets).join(', ')}`)
const out = resolve(args.out ?? '.')
const cache = resolve(args.cache ?? join(root, 'target/onnxruntime-cache'))
mkdirSync(out, { recursive: true })

const written = []
for (const d of pin.downloads) {
  const archive = await download(d.url, d.sha256, cache)
  const data = extract(archive, d.files)
  d.files.forEach((f, i) => {
    writeFileSync(join(out, f.to), data[i])
    written.push(f.to)
  })
}
if (!written.includes(pin.library)) throw new Error(`${target}: no download provides ${pin.library}`)

const record = {
  version: pin.version,
  library: pin.library,
  providers: pin.providers,
  files: written,
}
writeFileSync(join(out, 'onnxruntime.json'), JSON.stringify(record, null, 2) + '\n')
console.log(`ONNX Runtime ${pin.version} for ${target} (${pin.providers.join(', ')}): ${[...written, 'onnxruntime.json'].join(', ')}`)
