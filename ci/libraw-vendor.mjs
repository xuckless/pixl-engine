// Re-vendors LibRaw into libraw-src/LibRaw from the tarball ci/libraw.json
// pins: download (cached, SHA-256 checked), then copy the listed files and
// directories out of it unmodified. Run from the repository root:
//
//   node ci/libraw-vendor.mjs [--cache <dir>]
//
// CI's lint job runs it and fails on `git diff`, so the vendored tree is
// always exactly the pinned release (the CDDL source we ship beside the
// binary is that tarball, byte for byte).

import { mkdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { tmpdir } from 'node:os'

import { download, readTarGz } from './pinned.mjs'

const pins = JSON.parse(readFileSync('ci/libraw.json', 'utf8'))
const at = process.argv.indexOf('--cache')
const cache = at > 0 ? process.argv[at + 1] : join(tmpdir(), 'pixl-libraw')
const archive = await download(pins.url, pins.sha256, cache)
const files = readTarGz(readFileSync(archive))

const out = 'libraw-src/LibRaw'
rmSync(out, { recursive: true, force: true })
let written = 0
for (const [path, data] of [...files.entries()].sort(([a], [b]) => (a < b ? -1 : 1))) {
  if (!path.startsWith(pins.root)) continue
  const rel = path.slice(pins.root.length)
  const wanted = pins.vendor.some((v) => (v.endsWith('/') ? rel.startsWith(v) : rel === v))
  if (!wanted) continue
  const to = join(out, rel)
  mkdirSync(dirname(to), { recursive: true })
  writeFileSync(to, data)
  written++
}
if (written === 0) throw new Error(`nothing under ${pins.root} matched ${pins.vendor.join(', ')}`)
console.log(`vendored ${written} files of LibRaw ${pins.version} into ${out}`)
