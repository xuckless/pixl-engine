#!/usr/bin/env node
// Copy the shared libraries a built .node needs at runtime into the directory
// beside it, so the platform npm package is self-contained.
//
// Why shared and not static: libheif and libde265 are LGPL. Linking them
// dynamically satisfies the licence for a consumer; static
// linking would not. pixl_libraw (LibRaw, LGPL-2.1 or CDDL-1.0, with PIXL's
// MIT shim) is PIXL's own build of a shared library for the same reason: a
// user can rebuild it from the sources shipped beside it and put it in
// place. Everything else the engine uses (libjxl, libjpeg-turbo, libwebp,
// Little CMS, aom) is permissively licensed and linked statically.
//
//   node scripts/bundle-shared-libs.mjs --lib-dir <vcpkg>/installed/<triplet>/lib --out . \
//       [--bin-dir <vcpkg>/installed/<triplet>/bin] [--own-dir <cargo target>/<triple>/release]
//
// --own-dir: where the build left pixl_libraw (libraw-src copies it into the
//        profile's output directory). It is copied beside the .node on every
//        platform; on macOS its install name becomes @loader_path/<name>, it
//        is signed ad hoc again, and the .node's reference to it is rewritten
//        like the others.
//
// macOS: copies each dylib the .node references (transitively) from lib-dir
//        and rewrites install names to @loader_path so the group resolves
//        relative to itself. Requires otool + install_name_tool (Xcode CLT).
// Windows: copies every DLL in bin-dir. That directory holds exactly what the
//        vcpkg ports we asked for produced (heif, de265, aom and their few
//        dependencies), so no import-table walk is needed — and walking one
//        would need `dumpbin`, whose developer shell makes rustc pick the
//        wrong `link.exe` under bash. lib.js puts the package directory on
//        PATH before the addon loads.
// Linux: nothing is bundled; CI runs the engine tests there against distro
//        libraries and the Linux package is not shipped to users.

import { execFileSync } from 'node:child_process'
import { copyFileSync, existsSync, readdirSync, readFileSync, writeFileSync } from 'node:fs'
import { basename, join, resolve } from 'node:path'
import { findLibraw, librawName } from './libraw-name.mjs'

const args = Object.fromEntries(
  process.argv.slice(2).map((a, i, all) => (a.startsWith('--') ? [a.slice(2), all[i + 1]] : [])).filter((x) => x.length),
)
const out = resolve(args.out ?? '.')
const libDir = args['lib-dir'] ? resolve(args['lib-dir']) : null
const binDir = args['bin-dir'] ? resolve(args['bin-dir']) : libDir

const node = readdirSync(out).find((f) => f.endsWith('.node'))
if (!node) throw new Error(`no .node file in ${out}`)
const nodePath = join(out, node)

const bundled = []

// PIXL's own library first, so the .node's @rpath reference to it finds it
// in place below.
if (args['own-dir']) {
  const name = librawName()
  const src = findLibraw(resolve(args['own-dir']), name)
  if (!src) throw new Error(`no ${name} under ${args['own-dir']}: the build should have left pixl_libraw there`)
  const dest = join(out, name)
  copyFileSync(src, dest)
  if (process.platform === 'darwin') {
    execFileSync('chmod', ['u+w', dest])
    execFileSync('install_name_tool', ['-id', `@loader_path/${name}`, dest])
    // install_name_tool invalidates the linker's ad-hoc signature; arm64
    // refuses to load an unsigned dylib.
    execFileSync('codesign', ['--force', '--sign', '-', dest])
  }
  bundled.push(name)
}

function bundleMac(file) {
  // `otool -L` lists the file's own install name (LC_ID_DYLIB) among the
  // dependencies; `otool -D` tells us which line that is so we can skip it.
  const selfId = (execFileSync('otool', ['-D', file], { encoding: 'utf8' }).split('\n')[1] ?? '').trim()
  const lines = execFileSync('otool', ['-L', file], { encoding: 'utf8' }).split('\n').slice(1)
  for (const line of lines) {
    const dep = line.trim().split(' ')[0]
    if (!dep || dep === selfId) continue
    if (dep.startsWith('/usr/lib/') || dep.startsWith('/System/')) continue
    const name = basename(dep)
    const dest = join(out, name)
    const isRpathOrAbs = dep.startsWith('@rpath/') || dep.startsWith('/')
    if (!isRpathOrAbs) continue
    if (!existsSync(dest)) {
      const src = dep.startsWith('/') && existsSync(dep) ? dep : libDir && existsSync(join(libDir, name)) ? join(libDir, name) : null
      if (!src) {
        if (dep.startsWith('/opt/homebrew') || dep.startsWith('/usr/local')) {
          throw new Error(`${file} links ${dep} from Homebrew; a shipped binary must not. Point --lib-dir at the vcpkg tree.`)
        }
        continue
      }
      copyFileSync(src, dest)
      execFileSync('chmod', ['u+w', dest])
      execFileSync('install_name_tool', ['-id', `@loader_path/${name}`, dest])
      bundled.push(name)
      bundleMac(dest)
    }
    execFileSync('install_name_tool', ['-change', dep, `@loader_path/${name}`, file])
  }
}

function bundleWin() {
  if (!binDir || !existsSync(binDir)) throw new Error('--bin-dir is required on Windows')
  for (const dll of readdirSync(binDir).filter((f) => /\.dll$/i.test(f))) {
    const dest = join(out, dll)
    if (existsSync(dest)) continue
    copyFileSync(join(binDir, dll), dest)
    bundled.push(dll)
  }
}

if (process.platform === 'darwin') bundleMac(nodePath)
else if (process.platform === 'win32') bundleWin()

// Make the platform package ship what was copied.
const pkgPath = join(out, 'package.json')
if (existsSync(pkgPath) && bundled.length) {
  const pkg = JSON.parse(readFileSync(pkgPath, 'utf8'))
  pkg.files = [...new Set([...(pkg.files ?? []), ...bundled])]
  writeFileSync(pkgPath, JSON.stringify(pkg, null, 2) + '\n')
}

console.log(bundled.length ? `bundled: ${bundled.join(', ')}` : 'nothing to bundle')
