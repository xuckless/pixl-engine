#!/usr/bin/env node
// Rebuild pixl_libraw from the sources shipped beside the addon and put the
// rebuild in place of the library there — what libraw-src/REBUILD.md tells a
// user to do, done the way a user would: unpack the two archives, configure
// and build with plain CMake, replace the file. CI and the release run the
// RAW test again afterwards, so the shipped library is shown replaceable.
//
//   node scripts/rebuild-libraw.mjs --sources <dir with the archives> --addon <dir with the .node> [--work <dir>]
//
// The archives are bundle-libraw-source.mjs's: LibRaw-<v>.tar.gz and
// pixl_libraw-<engine version>-source.tar.gz.

import { execFileSync } from 'node:child_process'
import { copyFileSync, existsSync, mkdirSync, readdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { dirname, join, resolve } from 'node:path'
import { readTarGz, sha256 } from '../../../ci/pinned.mjs'
import { librawName } from './libraw-name.mjs'

const args = Object.fromEntries(
  process.argv.slice(2).map((a, i, all) => (a.startsWith('--') ? [a.slice(2), all[i + 1]] : [])).filter((x) => x.length),
)
const sources = resolve(args.sources ?? 'stage')
const addon = resolve(args.addon ?? '.')
const work = resolve(args.work ?? join(tmpdir(), 'pixl-libraw-rebuild'))

function unpack(archive) {
  const files = readTarGz(readFileSync(archive))
  for (const [path, data] of files) {
    const to = join(work, path)
    mkdirSync(dirname(to), { recursive: true })
    writeFileSync(to, data)
  }
  return [...files.keys()][0].split('/')[0]
}

const pick = (re) => {
  const found = readdirSync(sources).filter((f) => re.test(f))
  if (found.length !== 1) throw new Error(`expected one ${re} in ${sources}, found ${found.join(', ') || 'none'}`)
  return join(sources, found[0])
}
rmSync(work, { recursive: true, force: true })
mkdirSync(work, { recursive: true })
const libraw = unpack(pick(/^LibRaw-.*\.tar\.gz$/))
const shim = unpack(pick(/^pixl_libraw-.*-source\.tar\.gz$/))

const build = join(work, 'build')
const run = (cmd, argv) => execFileSync(cmd, argv, { stdio: 'inherit' })
run('cmake', ['-S', join(work, shim), '-B', build, `-DLIBRAW_DIR=${join(work, libraw)}`, '-DCMAKE_BUILD_TYPE=Release'])
run('cmake', ['--build', build, '--config', 'Release', '--parallel'])

const name = librawName()
const built = [join(build, name), join(build, 'Release', name)].find(existsSync)
if (!built) throw new Error(`the rebuild made no ${name} under ${build}`)
const target = join(addon, name)
if (!existsSync(target)) throw new Error(`no ${name} beside the addon in ${addon} to replace`)
const before = sha256(readFileSync(target))
copyFileSync(built, target)
if (process.platform === 'darwin') {
  run('install_name_tool', ['-id', `@loader_path/${name}`, target])
  run('codesign', ['--force', '--sign', '-', target])
}
const after = sha256(readFileSync(target))
console.log(
  `pixl_libraw rebuilt from ${libraw} and ${shim}: ${name} ${before.slice(0, 12)}… → ${after.slice(0, 12)}…` +
    (before === after ? ' (the same bytes: a reproducible build)' : ''),
)
