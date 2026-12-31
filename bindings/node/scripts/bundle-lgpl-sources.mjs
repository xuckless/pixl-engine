#!/usr/bin/env node
// Put the complete corresponding source of every LGPL library vcpkg built
// for this package beside it (libheif and libde265, LGPL-3.0), with the
// LGPL-3.0 and the GPL-3.0 it incorporates. The libraries ship as shared
// libraries, so a user can replace them; GPLv3 §6(d), which LGPL-3.0 relies
// on, asks that their source be offered from the same place as the object
// code, and the package is that place.
//
//   node scripts/bundle-lgpl-sources.mjs --vcpkg-root <root> --triplet <t> --out <stage> [--cache <dir>]
//
// For each port installed for the triplet whose declared licence
// (ports/<port>/vcpkg.json) is LGPL:
// - `<port>-<version>-source.tar.gz`: the release archive the port builds
//   from — its portfile's vcpkg_from_github REPO and REF — downloaded from
//   GitHub and held to the portfile's SHA-512, so it is byte for byte what
//   vcpkg unpacked;
// - `<port>-<version>-vcpkg-port.tar.gz`: everything in ports/<port> (the
//   portfile, its patches, vcpkg.json) and a VCPKG.txt naming the vcpkg
//   commit, the triplet and the installed version: with the archive, the
//   source vcpkg built.
// A port whose installed version differs from its ports tree (a vcpkg
// updated since it built) fails: its source would not be the one shipped.
// A GPL (not LGPL) port fails too: it must not be in the addon.

import { createHash } from 'node:crypto'
import { execFileSync } from 'node:child_process'
import { copyFileSync, existsSync, mkdirSync, readdirSync, readFileSync, renameSync, statSync, writeFileSync } from 'node:fs'
import { dirname, join, relative, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { writeTarGz } from '../../../ci/pinned.mjs'
import { stagedPorts } from './libraw-name.mjs'

const args = Object.fromEntries(
  process.argv.slice(2).map((a, i, all) => (a.startsWith('--') ? [a.slice(2), all[i + 1]] : [])).filter((x) => x.length),
)
const here = resolve(dirname(fileURLToPath(import.meta.url)), '..')
const vcpkgRoot = resolve(args['vcpkg-root'] ?? process.env.VCPKG_ROOT ?? '')
const triplet = args.triplet
const out = resolve(args.out ?? 'stage')
const cache = resolve(args.cache ?? join(here, '../../target/lgpl-cache'))
if (!triplet || !existsSync(join(vcpkgRoot, 'ports'))) {
  throw new Error('--vcpkg-root (a vcpkg checkout, with ports/) and --triplet are required')
}
mkdirSync(out, { recursive: true })
mkdirSync(cache, { recursive: true })

const info = join(vcpkgRoot, 'installed/vcpkg/info')
const all = readdirSync(info)
  .map((f) => f.match(/^(.+?)_([^_]+)_(.+)\.list$/))
  .filter((m) => m && m[3] === triplet)
  // A port revision (`1.23.2#1`) is the port's, not the library's version.
  .map(([, port, version]) => ({ port, version: version.replace(/#\d+$/, '') }))
// Only the ports this package ships a library of (bundle-shared-libs.mjs
// staged them already): a shared vcpkg tree can hold others.
const shippedPorts = stagedPorts(out, all.map((p) => p.port))
const installed = all.filter((p) => shippedPorts.includes(p.port))
if (installed.length === 0) throw new Error(`no library staged in ${out} is a port installed for ${triplet} under ${info}`)

const portVersion = (manifest) =>
  manifest.version ?? manifest['version-semver'] ?? manifest['version-date'] ?? manifest['version-string']

function sha512(path) {
  return createHash('sha512').update(readFileSync(path)).digest('hex')
}

async function fetchArchive(url, digest, name) {
  const at = join(cache, name)
  if (existsSync(at) && sha512(at) === digest) return at
  const res = await fetch(url, { redirect: 'follow' })
  if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`)
  writeFileSync(`${at}.part`, Buffer.from(await res.arrayBuffer()))
  const got = sha512(`${at}.part`)
  if (got !== digest) throw new Error(`${url}: SHA-512 ${got}, the portfile says ${digest}`)
  renameSync(`${at}.part`, at)
  return at
}

function filesUnder(dir) {
  return readdirSync(dir)
    .sort()
    .flatMap((f) => (statSync(join(dir, f)).isDirectory() ? filesUnder(join(dir, f)) : [join(dir, f)]))
}

let commit = 'unknown'
try {
  commit = execFileSync('git', ['-C', vcpkgRoot, 'rev-parse', 'HEAD'], {
    encoding: 'utf8',
    stdio: ['ignore', 'pipe', 'ignore'],
  }).trim()
} catch {
  // A vcpkg that is not a git checkout: the version below still pins the port.
}

const shipped = []
for (const { port, version } of installed) {
  const dir = join(vcpkgRoot, 'ports', port)
  const manifestPath = join(dir, 'vcpkg.json')
  if (!existsSync(manifestPath)) continue
  const manifest = JSON.parse(readFileSync(manifestPath, 'utf8'))
  const licence = manifest.license ?? ''
  if (/(^|[^L])GPL/.test(licence)) throw new Error(`${port} is ${licence}: a GPL library must not ship in the addon`)
  if (!/LGPL/.test(licence)) continue
  if (portVersion(manifest) !== version) {
    throw new Error(
      `${port} ${version} is installed for ${triplet}, but ports/${port} is now ${portVersion(manifest)}: ` +
        'rebuild it (vcpkg install) so the source shipped is the one built',
    )
  }
  const portfile = readFileSync(join(dir, 'portfile.cmake'), 'utf8')
  const call = portfile.match(/vcpkg_from_github\(([\s\S]*?)\)/)
  if (!call) throw new Error(`ports/${port}/portfile.cmake has no vcpkg_from_github: teach this script its source`)
  const field = (key) => call[1].match(new RegExp(`\\b${key}\\s+"?([^"\\s]+)"?`))?.[1]
  const repo = field('REPO')
  const ref = field('REF')?.replace(/\$\{VERSION\}/g, version)
  const digest = field('SHA512')
  if (!repo || !ref || !digest || ref.includes('${')) {
    throw new Error(`ports/${port}/portfile.cmake: cannot read REPO/REF/SHA512 (${repo}, ${ref})`)
  }
  const url = `https://github.com/${repo}/archive/${ref}.tar.gz`
  const archive = await fetchArchive(url, digest, `${repo.replace('/', '-')}-${ref}.tar.gz`)
  const source = `${port}-${version}-source.tar.gz`
  copyFileSync(archive, join(out, source))

  const portFiles = new Map(filesUnder(dir).map((f) => [`${port}-${version}-vcpkg-port/${relative(dir, f).replace(/\\/g, '/')}`, readFileSync(f)]))
  portFiles.set(
    `${port}-${version}-vcpkg-port/VCPKG.txt`,
    Buffer.from(
      [
        `${port} ${version}, as built for this package by vcpkg:`,
        `  vcpkg commit: ${commit}`,
        `  triplet: ${triplet}`,
        `  source: ${url}`,
        `  SHA-512: ${digest}`,
        '',
        `The source is ${source} (that archive, unchanged); vcpkg applies the`,
        'patches beside this file as portfile.cmake says, and builds with the',
        'options it states. https://github.com/microsoft/vcpkg documents the tool.',
        '',
      ].join('\n'),
    ),
  )
  const portArchive = `${port}-${version}-vcpkg-port.tar.gz`
  writeFileSync(join(out, portArchive), writeTarGz(portFiles))
  shipped.push(`${port} ${version} (${licence}): ${source}, ${portArchive}`)
}

if (shipped.length) {
  for (const text of ['LGPL-3.0.txt', 'GPL-3.0.txt']) copyFileSync(join(here, 'licences', text), join(out, text))
}
console.log(shipped.length ? `LGPL sources:\n  ${shipped.join('\n  ')}\n  + LGPL-3.0.txt, GPL-3.0.txt` : 'no LGPL port to ship')
