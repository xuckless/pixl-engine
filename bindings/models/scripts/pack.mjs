#!/usr/bin/env node
// Lay out one npm package per shipped model, @xuckless/pixl-model-<id>, from
// roster.json: the model's files (downloaded and SHA-checked, cached), its
// licence text(s), a NOTICE with where it came from, and a package.json at the
// entry's content version that records every file's SHA-256 under `pixl`.
//
//   node scripts/pack.mjs --out <dir> [--cache <dir>] [--only id,id] [--skip-published]
//
// --skip-published asks the registry for each package@version first (npm view,
// so NODE_AUTH_TOKEN must reach GitHub Packages). Whether a version exists is
// `npm view <pkg>@<v> version`: GitHub Packages leaves custom package.json
// fields such as `pixl` out of what `npm view` serves, so the content is read
// from the published tarball instead (`npm pack <pkg>@<v>`, then `pixl.sha256`
// in the package.json inside). One that is published with the same hashes is
// skipped; one published with other hashes is an error — its content changed
// without a version bump. An answer that is neither the version nor a 404 (no
// token, the registry down) is an error too, never "not published". A package
// over the registry's 256 MB cap is refused by name before anything is written
// for it.
//
//   node scripts/pack.mjs --on-demand --from <dir> --out <dir> [--only id,id]
//
// --on-demand lays out the roster's `on_demand` models instead, the ones
// offered as downloads and never packed: one folder per model with its files
// (copied from --from, each SHA-checked against the roster), its licence
// texts, NOTICE.md (index.js notice()) and a manifest.json of names, sizes and
// hashes, ready to upload to object storage. It writes only to
// --out, which it requires: nothing is published or uploaded.

import { execFileSync } from 'node:child_process'
import { createHash } from 'node:crypto'
import { copyFileSync, createReadStream, existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { createRequire } from 'node:module'
import { tmpdir } from 'node:os'
import { dirname, join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { download } from '../../../ci/pinned.mjs'

const args = Object.fromEntries(
  process.argv
    .slice(2)
    .map((a, i, all) => (a.startsWith('--') ? [a.slice(2), all[i + 1]?.startsWith('--') ? true : (all[i + 1] ?? true)] : []))
    .filter((x) => x.length),
)
const here = resolve(dirname(fileURLToPath(import.meta.url)), '..')
const root = resolve(here, '../..')
const roster = JSON.parse(readFileSync(join(here, 'roster.json'), 'utf8'))
const out = resolve(args.out ?? join(root, 'target/models-dist'))
const cache = resolve(args.cache ?? join(root, 'target/models-cache'))
const only = typeof args.only === 'string' ? new Set(args.only.split(',')) : null
const CAP = 256 * 1024 * 1024
// Room for the tarball's own headers and the texts beside the model.
const MARGIN = 4 * 1024 * 1024

const npm = process.platform === 'win32' ? 'npm.cmd' : 'npm'
const shell = process.platform === 'win32'

// Run npm; a 404 is `null` ("not there"), any other failure is an error.
function ask(argv, cwd) {
  try {
    return execFileSync(npm, argv, { encoding: 'utf8', stdio: ['ignore', 'pipe', 'pipe'], cwd, shell }).trim()
  } catch (e) {
    const said = `${e.stderr ?? ''}${e.stdout ?? ''}`
    if (/\bE404\b/.test(said)) return null
    throw new Error(`npm ${argv.join(' ')} failed: ${said.trim().split('\n').slice(0, 4).join(' | ') || e.message}`)
  }
}

// The `pixl.sha256` the published tarball carries, or `undefined` when it has
// no such record. `npm pack` fetches the registry's tarball; tar reads the
// package.json out of it.
function publishedHashes(name, version) {
  const dir = mkdtempSync(join(tmpdir(), 'pixl-pack-'))
  try {
    const packed = ask(['pack', `${name}@${version}`, '--pack-destination', dir, '--silent'])
    if (!packed) throw new Error(`npm pack ${name}@${version} found no tarball`)
    const file = packed.split('\n').pop().trim()
    const json = execFileSync('tar', ['-xzOf', join(dir, file), 'package/package.json'], {
      encoding: 'utf8',
      maxBuffer: 16 * 1024 * 1024,
    })
    return JSON.parse(json).pixl?.sha256
  } finally {
    rmSync(dir, { recursive: true, force: true })
  }
}

const sorted = (o) => Object.fromEntries(Object.entries(o).sort(([x], [y]) => (x < y ? -1 : 1)))

// `undefined`: not published. Otherwise the hashes it was published with.
function published(name, version) {
  if (ask(['view', `${name}@${version}`, 'version']) !== version) return undefined
  return publishedHashes(name, version) ?? {}
}

if (args['on-demand']) {
  if (typeof args.out !== 'string' || typeof args.from !== 'string') {
    throw new Error('--on-demand needs --from <dir> (the downloaded files) and --out <dir> (where to lay them out)')
  }
  const models = createRequire(import.meta.url)('../index.js')
  const from = resolve(args.from)
  const sha256Of = (file) =>
    new Promise((ok, fail) => {
      const h = createHash('sha256')
      createReadStream(file)
        .on('data', (d) => h.update(d))
        .on('end', () => ok(h.digest('hex')))
        .on('error', fail)
    })
  const laidOut = []
  for (const m of models.onDemand()) {
    if (only && !only.has(m.id)) continue
    const dir = join(out, m.id)
    rmSync(dir, { recursive: true, force: true })
    mkdirSync(dir, { recursive: true })
    for (const f of m.files) {
      const src = join(from, f.name)
      if (!existsSync(src)) throw new Error(`${m.id}: ${f.name} is not in ${from}`)
      const got = await sha256Of(src)
      if (got !== f.sha256) throw new Error(`${m.id}: ${f.name} is ${got}, the roster pins ${f.sha256}`)
      copyFileSync(src, join(dir, f.name))
    }
    for (const t of m.licence_texts) copyFileSync(t.path, join(dir, t.name))
    writeFileSync(join(dir, 'NOTICE.md'), m.notice)
    const listed = m.files.map((f) => ({ name: f.name, bytes: f.bytes, sha256: f.sha256 }))
    writeFileSync(
      join(dir, 'manifest.json'),
      JSON.stringify({ id: m.id, version: m.version, kind: m.kind, licence: m.licence.spdx, bytes: m.bytes, files: listed }, null, 2) + '\n',
    )
    laidOut.push(`${m.id}@${m.version} (${(m.bytes / 1048576).toFixed(1)} MB)`)
  }
  console.log(laidOut.length ? `laid out in ${out} (nothing uploaded):\n  ${laidOut.join('\n  ')}` : 'nothing to lay out')
  process.exit(0)
}

mkdirSync(out, { recursive: true })
const laid = []
for (const m of roster.models) {
  if (!m.ship || (only && !only.has(m.id))) continue
  const name = `@xuckless/pixl-model-${m.id}`
  const sha256 = Object.fromEntries(m.files.map((f) => [f.name, f.sha256]))
  const bytes = m.files.reduce((n, f) => n + f.bytes, 0)
  if (bytes > CAP - MARGIN) {
    throw new Error(`${name}: ${(bytes / 1048576).toFixed(1)} MB of files, over the registry's 256 MB package cap`)
  }
  if (args['skip-published']) {
    const there = published(name, m.version)
    if (there) {
      const same = JSON.stringify(sorted(there)) === JSON.stringify(sorted(sha256))
      if (!same) {
        throw new Error(`${name}@${m.version} is published with other files; bump its version in roster.json`)
      }
      console.log(`${name}@${m.version} is published with these files; skipping`)
      continue
    }
  }
  const dir = join(out, m.id)
  rmSync(dir, { recursive: true, force: true })
  mkdirSync(dir, { recursive: true })
  for (const f of m.files) {
    const url = f.url ?? `gh://${roster.release.repo}/${roster.release.tag}/${f.release}`
    const cached = await download(url, f.sha256, cache, f.name)
    copyFileSync(cached, join(dir, f.name))
  }
  const texts = [['LICENSE', m.licence.text]]
  if (m.licence.also) texts.push([`LICENSE-${m.licence.also.replace(/\.txt$/, '')}`, m.licence.also])
  for (const [to, from] of texts) copyFileSync(join(here, 'licences', from), join(dir, to))
  writeFileSync(
    join(dir, 'NOTICE.md'),
    [
      `# ${m.title}`,
      '',
      `Weights: ${m.licence.spdx}, ${m.licence.holder}. Upstream ${m.upstream.repo}${m.upstream.commit ? ` at ${m.upstream.commit}` : ''}.`,
      ...(m.upstream.weights ? [`Weights from: ${m.upstream.weights}.`] : []),
      `ONNX: ${m.upstream.onnx}.`,
      '',
      `Training data: ${m.caveat}`,
      '',
      `Measured by pixl-engine's tests: ${m.measured}.`,
      '',
      ...m.files.map((f) => `- \`${f.name}\` ${f.bytes} bytes, sha256 \`${f.sha256}\``),
      '',
    ].join('\n'),
  )
  const pkg = {
    name,
    version: m.version,
    description: `${m.title} — a model for pixl-engine (${m.kind}); see @xuckless/pixl-models.`,
    license: m.licence.spdx,
    repository: { type: 'git', url: 'git+https://github.com/xuckless/pixl-engine.git' },
    files: [...m.files.map((f) => f.name), ...texts.map(([to]) => to), 'NOTICE.md'],
    publishConfig: { registry: 'https://npm.pkg.github.com', access: 'restricted' },
    pixl: { id: m.id, kind: m.kind, sha256 },
  }
  writeFileSync(join(dir, 'package.json'), JSON.stringify(pkg, null, 2) + '\n')
  laid.push(`${name}@${m.version} (${(bytes / 1048576).toFixed(1)} MB)`)
}
console.log(laid.length ? `laid out in ${out}:\n  ${laid.join('\n  ')}` : 'nothing to lay out')
