// The shared libraries beside the addon: pixl_libraw's file name on a
// platform and where a build left it (LibRaw and PIXL's shim, built by
// libraw-src/CMakeLists.txt), and which vcpkg ports a stage ships.

import { existsSync, readdirSync, statSync } from 'node:fs'
import { join } from 'node:path'

/** What the addon loads beside itself. */
export function librawName(platform = process.platform) {
  if (platform === 'win32') return 'pixl_libraw.dll'
  if (platform === 'darwin') return 'libpixl_libraw.dylib'
  return 'libpixl_libraw.so'
}

/**
 * The library a build left under a profile's output directory (e.g.
 * target/ci, target/x86_64-apple-darwin/release): libraw-src's build script
 * copies it there; a cache that dropped the copy still has it in the build
 * script's own output (build/libraw-src-<hash>/out/{lib,bin}), newest first.
 * Null when neither has it.
 */
export function findLibraw(profileDir, name = librawName()) {
  const copied = join(profileDir, name)
  if (existsSync(copied)) return copied
  const build = join(profileDir, 'build')
  if (!existsSync(build)) return null
  const found = readdirSync(build)
    .filter((d) => d.startsWith('libraw-src-'))
    .flatMap((d) => ['lib', 'bin'].map((sub) => join(build, d, 'out', sub, name)))
    .filter(existsSync)
    .sort((a, b) => statSync(b).mtimeMs - statSync(a).mtimeMs)
  return found[0] ?? null
}

/**
 * The vcpkg ports among `ports` that a shared library staged in `dir` is
 * named after (`libheif` → `heif.dll`, `libheif.1.23.4.dylib`): the ones
 * this package ships. A vcpkg tree can hold ports for other projects (the
 * MacBook's is shared), which ship nothing here.
 */
export function stagedPorts(dir, ports) {
  const libs = readdirSync(dir).filter((f) => /\.(dylib|dll|so)(\.|$)/i.test(f)).map((f) => f.toLowerCase())
  return ports.filter((p) => libs.some((f) => f.includes(p.replace(/^lib/, '').toLowerCase())))
}
