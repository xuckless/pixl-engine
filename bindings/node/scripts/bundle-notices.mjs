#!/usr/bin/env node
// Write THIRD-PARTY-NOTICES.txt for one platform package: every piece of
// third-party software the package carries, each with the licence text or
// notice its licence asks to accompany it. It is the file a host app's
// licence screen shows.
//
//   node scripts/bundle-notices.mjs --target <rust triple> --out <stage> \
//       [--vcpkg-installed <vcpkg>/installed/<triplet> --vcpkg-root <vcpkg>] [--cargo-about <path>]
//
// What it lists, and where each text comes from:
// - the Rust crates the addon links: cargo-about over Cargo.lock for this
//   target and the release's features (ci/about.toml, ci/about.hbs), which
//   fails on a crate whose licence it cannot resolve;
// - the C libraries compiled into the addon (libjpeg-turbo, Little CMS,
//   libwebp, libjxl with Highway, Brotli and skcms): their own licence files,
//   from the sources the crates vendor;
// - the shared libraries beside it: pixl_libraw (LibRaw's notice and the
//   shim's MIT licence), the vcpkg ports (libheif, libde265, aom: vcpkg's
//   copyright file of each), ONNX Runtime and DirectML (the licence files
//   bundle-onnxruntime.mjs put in the stage directory);
// - the data compiled into the addon: PIXL's camera colour database, whose
//   NOTICE.txt credits what it was fitted from, with rawtoaces-data's
//   Apache-2.0 text (both committed beside it in data/camera-colour/), and
//   PixlRGB (docs/pixlrgb/NOTICE.txt: its terms and the CIE's credit);
// - code adapted into PIXL from others: the storytold craft projects (MIT),
//   OpenCV and MediaPipe (Apache-2.0), in licences/;
// - PIXL itself, whose own copyright heads the file.
//
// Every expected file must exist: a missing one fails the build, so a
// package never ships without a notice it needs. Run it after the other
// bundle scripts, which put the files it reads into <stage>.

import { execFileSync } from 'node:child_process'
import { existsSync, readdirSync, readFileSync, writeFileSync } from 'node:fs'
import { dirname, join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { stagedPorts } from './libraw-name.mjs'

const args = Object.fromEntries(
  process.argv.slice(2).map((a, i, all) => (a.startsWith('--') ? [a.slice(2), all[i + 1]] : [])).filter((x) => x.length),
)
const root = resolve(dirname(fileURLToPath(import.meta.url)), '../../..')
const target = args.target
if (!target) throw new Error('--target <rust triple> is required')
const out = resolve(args.out ?? 'stage')
const cargoAbout = args['cargo-about'] ?? 'cargo-about'
const manifest = join(root, 'bindings/node/Cargo.toml')
const features = ['vendored', 'enhance']
const version = JSON.parse(readFileSync(join(root, 'bindings/node/package.json'), 'utf8')).version

/** PIXL's own copyright, as the shim's MIT licence states it. */
const PIXL_COPYRIGHT = 'Copyright (c) 2026 Syed Ali (xuckless), PixlFoundation'

const RULE = '='.repeat(80)
const read = (path) => {
  if (!existsSync(path)) throw new Error(`a notice's source is missing: ${path}`)
  return readFileSync(path, 'utf8').replace(/\r\n/g, '\n').trimEnd()
}
const section = (title, body) => `${RULE}\n${title}\n${RULE}\n\n${body}\n`

// ── The Rust crates ──────────────────────────────────────────────────────────

const rust = execFileSync(
  cargoAbout,
  [
    'generate',
    '-c', join(root, 'ci/about.toml'),
    '--manifest-path', manifest,
    '--features', features.join(' '),
    '--target', target,
    '--fail',
    '--locked',
    join(root, 'ci/about.hbs'),
  ],
  { encoding: 'utf8', maxBuffer: 64 << 20, stdio: ['ignore', 'pipe', 'inherit'] },
).trim()

// ── The C libraries compiled into the addon ──────────────────────────────────

const metadata = JSON.parse(
  execFileSync(
    'cargo',
    [
      'metadata', '--format-version', '1', '--locked',
      '--manifest-path', manifest,
      '--features', features.join(','),
      '--filter-platform', target,
    ],
    { encoding: 'utf8', maxBuffer: 256 << 20 },
  ),
)
const linked = new Set(metadata.resolve.nodes.map((n) => n.id))
const crateDir = (name) => {
  const found = metadata.packages.filter((p) => p.name === name && linked.has(p.id))
  if (found.length !== 1) throw new Error(`expected one ${name} in the ${target} build, found ${found.length}`)
  return dirname(found[0].manifest_path)
}
const grab = (file, re) => {
  const m = read(file).match(re)
  if (!m) throw new Error(`no version in ${file}`)
  return m[1]
}

const compiled = [
  {
    name: 'libjpeg-turbo',
    crate: 'turbojpeg-sys',
    version: (d) => grab(join(d, 'libjpeg-turbo/CMakeLists.txt'), /set\(VERSION ([0-9.]+)\)/),
    licence: 'IJG, BSD-3-Clause and zlib licences',
    files: ['libjpeg-turbo/LICENSE.md', 'libjpeg-turbo/README.ijg'],
  },
  {
    name: 'Little CMS',
    crate: 'lcms2-sys',
    version: (d) => {
      const v = grab(join(d, 'vendor/include/lcms2.h'), /#define LCMS_VERSION\s+(\d+)/)
      return `${Math.floor(v / 1000)}.${Math.floor(v / 10) % 100}`
    },
    licence: 'MIT',
    files: ['vendor/LICENSE'],
  },
  {
    name: 'libwebp',
    crate: 'libwebp-sys',
    version: (d) => grab(join(d, 'vendor/configure.ac'), /AC_INIT\(\[libwebp\], \[([0-9.]+)\]/),
    licence: 'BSD-3-Clause, with an additional patent grant',
    files: ['vendor/COPYING', 'vendor/PATENTS'],
  },
  {
    name: 'libjxl',
    crate: 'jpegxl-src',
    version: () => '0.11.2',
    licence: 'BSD-3-Clause, with an additional patent grant',
    files: ['libjxl/LICENSE', 'libjxl/PATENTS'],
  },
  {
    name: 'Highway (compiled into libjxl)',
    crate: 'jpegxl-src',
    version: null,
    licence: 'Apache-2.0 or BSD-3-Clause',
    files: ['libjxl/third_party/highway/LICENSE', 'libjxl/third_party/highway/LICENSE-BSD3'],
  },
  {
    name: 'Brotli (compiled into libjxl)',
    crate: 'jpegxl-src',
    version: null,
    licence: 'MIT',
    files: ['libjxl/third_party/brotli/LICENSE'],
  },
  {
    name: 'skcms (compiled into libjxl)',
    crate: 'jpegxl-src',
    version: null,
    licence: 'BSD-3-Clause',
    files: ['libjxl/third_party/skcms/LICENSE'],
  },
].map((c) => {
  const dir = crateDir(c.crate)
  return { ...c, version: c.version ? c.version(dir) : null, texts: c.files.map((f) => read(join(dir, f))) }
})

// ── Data compiled into the addon ─────────────────────────────────────────────

const data = [
  {
    name: "PIXL's camera colour database",
    licence:
      "PIXL's own fits; from rawtoaces-data (Apache-2.0) and the CIE's datasets (CC BY 4.0, CC BY-SA 4.0)",
    texts: ['data/camera-colour/NOTICE.txt', 'data/camera-colour/rawtoaces-data-LICENSE'].map((f) =>
      read(join(root, f)),
    ),
  },
  {
    name: "PixlRGB, PIXL's working space",
    licence: "PixlFoundation's, CC BY-SA 4.0; from the CIE's 1931 observer (CC BY 4.0)",
    texts: [read(join(root, 'docs/pixlrgb/NOTICE.txt'))],
  },
]

// ── Code ported into PIXL ────────────────────────────────────────────────────

const ported = [
  {
    name: 'LightCraft, PhotoCraft, craft-libs, FigCraft, FilmCraft and EffectCraft (adapted in part)',
    licence: 'MIT (each is MIT OR Apache-2.0; PIXL takes MIT)',
    texts: [read(join(root, 'licences/craft-NOTICE.txt'))],
  },
  {
    name: "OpenCV's and MediaPipe's face decoding (transcribed in part)",
    licence: 'Apache-2.0',
    texts: ['licences/faces-NOTICE.txt', 'licences/Apache-2.0.txt'].map((f) => read(join(root, f))),
  },
]

// ── The shared libraries beside it ───────────────────────────────────────────

const beside = []
beside.push({
  name: 'pixl_libraw (LibRaw 0.22.2 and PIXL\'s shim)',
  licence: 'LibRaw: CDDL-1.0 (or LGPL-2.1); the shim: MIT',
  note:
    'Sources beside it: LibRaw-0.22.2.tar.gz and pixl_libraw-' +
    version +
    '-source.tar.gz (REBUILD.md inside says how to rebuild the library and put it in place).',
  texts: [read(join(root, 'libraw-src/libraw-NOTICE.txt')), read(join(root, 'libraw-src/shim/LICENSE'))],
})

const vcpkg = args['vcpkg-installed'] ? resolve(args['vcpkg-installed']) : null
const vcpkgRoot = args['vcpkg-root'] ? resolve(args['vcpkg-root']) : null
const lgpl = []
const portNames = []
if (vcpkg) {
  const share = join(vcpkg, 'share')
  const ports = stagedPorts(
    out,
    readdirSync(share).filter((p) => !p.startsWith('vcpkg') && existsSync(join(share, p, 'copyright'))),
  )
  if (ports.length === 0) throw new Error(`no staged library is a vcpkg port with a copyright file under ${share}`)
  for (const port of ports.sort()) {
    portNames.push(port)
    let v = 'unknown'
    let declared = ''
    const spdx = join(share, port, 'vcpkg.spdx.json')
    if (existsSync(spdx)) {
      const doc = JSON.parse(read(spdx))
      const pkg = doc.packages?.find((p) => p.name === port)
      v = pkg?.versionInfo ?? v
      declared = pkg?.licenseDeclared ?? ''
    }
    // The port's own declaration (ports/<port>/vcpkg.json) decides; vcpkg's
    // SPDX file often says NOASSERTION, which declares nothing.
    const manifest = vcpkgRoot ? join(vcpkgRoot, 'ports', port, 'vcpkg.json') : null
    if (manifest && existsSync(manifest)) declared = JSON.parse(read(manifest)).license ?? declared
    if (/^NOASSERTION$/i.test(declared)) declared = ''
    const text = read(join(share, port, 'copyright'))
    // A copyleft port needs its source beside it: by its declared licence,
    // else by its text.
    const isLgpl = /LGPL/.test(declared) || (!declared && /GNU LESSER GENERAL PUBLIC LICENSE|Lesser General Public License/i.test(text))
    if (/(^|[^L])GPL/.test(declared)) throw new Error(`${port} is ${declared}: a GPL library must not ship in the addon`)
    if (isLgpl) {
      // Its source ships beside it (bundle-lgpl-sources.mjs ran first).
      const need = [`${port}-${v}-source.tar.gz`, `${port}-${v}-vcpkg-port.tar.gz`, 'LGPL-3.0.txt', 'GPL-3.0.txt']
      const missing = need.filter((f) => !existsSync(join(out, f)))
      if (missing.length) throw new Error(`${port} ${v} is LGPL, and ${missing.join(', ')} is not beside it`)
      lgpl.push(`${port} ${v}`)
    }
    beside.push({
      name: `${port} ${v} (vcpkg)`,
      licence: isLgpl ? 'LGPL-3.0 (the texts: LGPL-3.0.txt, GPL-3.0.txt)' : declared || 'see below',
      note: isLgpl
        ? `Its complete corresponding source is beside it: ${port}-${v}-source.tar.gz (the release archive vcpkg built from) and ${port}-${v}-vcpkg-port.tar.gz (vcpkg's portfile and patches).`
        : null,
      texts: [text],
    })
  }
}

for (const [prefix, what] of [
  ['onnxruntime', 'ONNX Runtime'],
  ['DirectML', 'DirectML'],
]) {
  const files = readdirSync(out).filter((f) => f.startsWith(`${prefix}-`) && f.endsWith('.txt')).sort()
  if (files.length === 0) continue
  beside.push({
    name: what,
    licence: 'see below',
    note: `Also beside it as ${files.join(', ')}.`,
    texts: files.map((f) => read(join(out, f))),
  })
}

// Every shared library staged beside the addon has its notice above: PIXL's
// own, ONNX Runtime's and DirectML's, or a vcpkg port's (its file is named
// after the port, `libheif` → `heif.dll`, `libheif.1.23.4.dylib`).
const covered = (file) =>
  /pixl_libraw/.test(file) ||
  /onnxruntime/i.test(file) ||
  /directml/i.test(file) ||
  portNames.some((p) => file.toLowerCase().includes(p.replace(/^lib/, '')))
const uncovered = readdirSync(out).filter((f) => /\.(dylib|dll|so)(\.|$)/i.test(f) && !covered(f))
if (uncovered.length) throw new Error(`no notice for ${uncovered.join(', ')} beside the addon`)

// ── The file ─────────────────────────────────────────────────────────────────

const lines = []
lines.push(`PIXL Engine ${version} (${target})`)
lines.push(`${PIXL_COPYRIGHT}. Licensed under the Mozilla Public License 2.0;`)
lines.push('the source is at https://github.com/xuckless/pixl-engine (MPL 2.0, https://mozilla.org/MPL/2.0/).')
lines.push('')
lines.push('This package contains third-party software, listed below with its licence.')
lines.push('Where a licence asks for its text or a notice to accompany the software, it')
lines.push('is reproduced in full further down.')
lines.push('')
lines.push('Libraries beside the addon:')
for (const b of beside) lines.push(`  - ${b.name}: ${b.licence}`)
lines.push('')
lines.push('Compiled into the addon:')
for (const c of compiled) lines.push(`  - ${c.name}${c.version ? ` ${c.version}` : ''}: ${c.licence}`)
lines.push('  - the Rust crates in the last part of this file')
lines.push('')
lines.push('Data compiled into the addon:')
for (const d of data) lines.push(`  - ${d.name}: ${d.licence}`)
if (lgpl.length) {
  lines.push('')
  lines.push(`${lgpl.join(' and ')} ${lgpl.length > 1 ? 'are' : 'is'} under the GNU LGPL 3.0, linked dynamically: you may`)
  lines.push('replace them beside the addon with versions you build yourself. Their complete')
  lines.push('corresponding source, the LGPL-3.0 and the GPL-3.0 it incorporates ship in this')
  lines.push('package (see each library below).')
}
lines.push('')

const parts = [lines.join('\n')]
for (const b of beside) parts.push(section(`${b.name}\n${b.licence}`, [b.note, ...b.texts].filter(Boolean).join('\n\n')))
for (const c of compiled) parts.push(section(`${c.name}${c.version ? ` ${c.version}` : ''}\n${c.licence}`, c.texts.join('\n\n')))
for (const d of data) parts.push(section(`${d.name}\n${d.licence}`, d.texts.join('\n\n')))
for (const p of ported) parts.push(section(`${p.name}\n${p.licence}`, p.texts.join('\n\n')))
parts.push(section('Rust crates', rust))

// One line ending throughout, whatever the checkout or a crate's own files use.
writeFileSync(join(out, 'THIRD-PARTY-NOTICES.txt'), (parts.join('\n') + '\n').replace(/\r\n/g, '\n'))
console.log(
  `THIRD-PARTY-NOTICES.txt for ${target}: ${beside.length} libraries beside, ${compiled.length} compiled in, ` +
    `${data.length} data, ` +
    `${(rust.match(/^ {4}\S+ \d/gm) ?? []).length} Rust crates`,
)
