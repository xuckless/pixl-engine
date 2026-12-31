#!/usr/bin/env node
// Put pixl_libraw beside the .node a local or CI build has just made, where
// the addon looks for it (rpath $ORIGIN / @loader_path; on Windows lib.js
// puts this directory on PATH). libraw-src's build script leaves the library
// in the profile's output directory; this copies it from there. Runs as each
// `postbuild`, with the profile that build used.
//
//   node scripts/copy-libraw.mjs --profile release|ci|debug
//
// napi always builds with `--target <triple>` (the host's, or the one given
// to `npm run build -- --target …`), so cargo leaves the addon and the
// library under <target dir>/<triple>/<profile>/. The directory copied from
// is the one holding the addon napi has just built: the newest pixl_node
// artifact among <target dir>/*/<profile>/. (<target dir>/<profile>/ is an
// engine build's: on a warm tree it held an older library, on a clean one
// nothing.) No library there fails the build.

import { execFileSync } from 'node:child_process'
import { copyFileSync, existsSync, readdirSync, statSync } from 'node:fs'
import { dirname, join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { findLibraw, librawName } from './libraw-name.mjs'

const args = Object.fromEntries(
  process.argv.slice(2).map((a, i, all) => (a.startsWith('--') ? [a.slice(2), all[i + 1]] : [])).filter((x) => x.length),
)
const here = resolve(dirname(fileURLToPath(import.meta.url)), '..')
const profile = args.profile ?? 'release'
const name = librawName()

// The target directory as napi finds it: CARGO_BUILD_TARGET_DIR, else cargo's
// own answer (CARGO_TARGET_DIR, .cargo/config, the workspace's target/).
const targetDir =
  process.env.CARGO_BUILD_TARGET_DIR ??
  JSON.parse(execFileSync('cargo', ['metadata', '--format-version', '1', '--no-deps'], { cwd: here, encoding: 'utf8' }))
    .target_directory

const addon = { win32: 'pixl_node.dll', darwin: 'libpixl_node.dylib' }[process.platform] ?? 'libpixl_node.so'
const built = readdirSync(targetDir, { withFileTypes: true })
  .filter((d) => d.isDirectory())
  .map((d) => join(targetDir, d.name, profile))
  .filter((dir) => existsSync(join(dir, addon)))
  .sort((a, b) => statSync(join(b, addon)).mtimeMs - statSync(join(a, addon)).mtimeMs)
if (!built.length) throw new Error(`no ${addon} under ${targetDir}/<triple>/${profile}: did napi build with --profile ${profile}?`)

const from = findLibraw(built[0], name)
if (!from) throw new Error(`no ${name} under ${built[0]}, beside the addon napi built: libraw-src's build script should have left it there`)
copyFileSync(from, join(here, name))
console.log(`pixl_libraw: ${from} → ${name}`)
