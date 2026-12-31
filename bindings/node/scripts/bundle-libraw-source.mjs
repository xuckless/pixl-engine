#!/usr/bin/env node
// Put pixl_libraw's sources and notice beside the .node. The addon loads
// pixl_libraw — LibRaw (LGPL-2.1 or CDDL-1.0) and PIXL's shim (MIT) — as a
// shared library, and its sources travel with every binary so that anyone
// can rebuild it and put it in place (libraw-src/REBUILD.md):
//
// - `LibRaw-<version>.tar.gz`: libraw.org's release exactly, held to the
//   SHA-256 pinned in ci/libraw.json — the same pin libraw-src/LibRaw is
//   vendored from;
// - `pixl_libraw-<engine version>-source.tar.gz`: the shim, its licence,
//   libraw-src/CMakeLists.txt (the build Cargo runs) and REBUILD.md, written
//   the same way on every machine;
// - `libraw-NOTICE.txt`.
//
//   node scripts/bundle-libraw-source.mjs --out <dir> [--cache <dir>]
//
// The release workflow's attach step ships everything in the stage
// directory.

import { copyFileSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { basename, dirname, join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { download, writeTarGz } from '../../../ci/pinned.mjs'

const args = Object.fromEntries(
  process.argv.slice(2).map((a, i, all) => (a.startsWith('--') ? [a.slice(2), all[i + 1]] : [])).filter((x) => x.length),
)
const root = resolve(dirname(fileURLToPath(import.meta.url)), '../../..')
const pins = JSON.parse(readFileSync(join(root, 'ci/libraw.json'), 'utf8'))
const out = resolve(args.out ?? '.')
const cache = resolve(args.cache ?? join(root, 'target/libraw-cache'))
mkdirSync(out, { recursive: true })

const archive = await download(pins.url, pins.sha256, cache)
const name = basename(new URL(pins.url).pathname)
copyFileSync(archive, join(out, name))
copyFileSync(join(root, 'libraw-src/libraw-NOTICE.txt'), join(out, 'libraw-NOTICE.txt'))

const version = JSON.parse(readFileSync(join(root, 'bindings/node/package.json'), 'utf8')).version
const dir = `pixl_libraw-${version}`
const shim = new Map(
  ['CMakeLists.txt', 'REBUILD.md', 'shim/LICENSE', 'shim/pixl_libraw.h', 'shim/pixl_libraw.cpp'].map((f) => [
    `${dir}/${f}`,
    readFileSync(join(root, 'libraw-src', f)),
  ]),
)
const shimName = `${dir}-source.tar.gz`
writeFileSync(join(out, shimName), writeTarGz(shim))
console.log(
  `LibRaw ${pins.version} source (${pins.sha256.slice(0, 12)}…), the shim's source and the notice: ${name}, ${shimName}, libraw-NOTICE.txt`,
)
