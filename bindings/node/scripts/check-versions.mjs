#!/usr/bin/env node
// Every place a release's version is written must say the same thing, and the
// committed loader must say nothing. release-please bumps these files together
// in one PR; this holds them together wherever that goes wrong — a hand edit,
// a partial bump, a `napi build` run outside `npm run build` that re-bakes the
// version into index.js (the loader then refuses every other version).
//
// Runs in CI on every PR (release PRs included) and in the release workflow
// before anything is built or published, where `--tag` also pins the tag.
//
//   node scripts/check-versions.mjs [--tag v0.13.0]

import { readFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import { dirname, join, relative } from 'node:path'

const args = Object.fromEntries(
  process.argv.slice(2).map((a, i, all) => (a.startsWith('--') ? [a.slice(2), all[i + 1]] : [])).filter((x) => x.length),
)
const binding = dirname(dirname(fileURLToPath(import.meta.url)))
const root = dirname(dirname(binding))
// A Windows checkout may carry CRLF line endings; the patterns below are
// written for LF.
const read = (path) => readFileSync(join(root, path), 'utf8').replace(/\r\n/g, '\n')

/** The `version` of a Cargo manifest's `[package]` table. */
function cargoVersion(path) {
  const m = read(path).match(/^\[package\][^[]*?^version\s*=\s*"([^"]+)"/ms)
  if (!m) throw new Error(`${path}: no [package] version`)
  return m[1]
}

/** The version Cargo.lock records for a workspace crate. */
function lockVersion(name) {
  const m = read('Cargo.lock').match(new RegExp(`^name = "${name}"\\nversion = "([^"]+)"`, 'm'))
  if (!m) throw new Error(`Cargo.lock: no entry for ${name}`)
  return m[1]
}

const packageJson = JSON.parse(read('bindings/node/package.json'))
const modelsJson = JSON.parse(read('bindings/models/package.json'))
const agentJson = JSON.parse(read('bindings/agent/package.json'))
const packageLock = JSON.parse(read('bindings/node/package-lock.json'))
const manifest = JSON.parse(read('.release-please-manifest.json'))

const sources = [
  ['Cargo.toml', cargoVersion('Cargo.toml')],
  ['Cargo.lock pixl-engine', lockVersion('pixl-engine')],
  ['bindings/node/Cargo.toml', cargoVersion('bindings/node/Cargo.toml')],
  ['Cargo.lock pixl-node', lockVersion('pixl-node')],
  ['bindings/host/Cargo.toml', cargoVersion('bindings/host/Cargo.toml')],
  ['Cargo.lock pixl-host', lockVersion('pixl-host')],
  ['bindings/c/Cargo.toml', cargoVersion('bindings/c/Cargo.toml')],
  ['Cargo.lock pixl-c', lockVersion('pixl-c')],
  ['bindings/node/package.json', packageJson.version],
  ['bindings/node/package-lock.json version', packageLock.version],
  ['bindings/node/package-lock.json packages[""]', packageLock.packages?.['']?.version],
  ['.release-please-manifest.json', manifest['.']],
  ['bindings/models/package.json', modelsJson.version],
  ['bindings/agent/package.json', agentJson.version],
  ['bindings/agent/package.json peerDependencies @xuckless/pixl-engine', agentJson.peerDependencies?.['@xuckless/pixl-engine']],
  ['bindings/agent/package.json peerDependencies @xuckless/pixl-models', agentJson.peerDependencies?.['@xuckless/pixl-models']],
]
if (args.tag) sources.push([`tag ${args.tag}`, args.tag.replace(/^v/, '')])

const problems = []
const expected = packageJson.version
for (const [where, version] of sources) {
  if (version !== expected) problems.push(`${where} says ${version}, bindings/node/package.json says ${expected}`)
}

// The loader must read its version from package.json and name none itself.
const loaderPath = join(binding, 'index.js')
const loader = readFileSync(loaderPath, 'utf8')
const where = relative(root, loaderPath)
if (!loader.includes("const { version: expectedVersion } = require('./package.json')")) {
  problems.push(`${where} does not read its version from package.json; rebuild with \`npm run build\` (its postbuild unbakes the version)`)
}
const literal = loader.match(/['"`]\d+\.\d+\.\d+[^'"`]*['"`]/)
if (literal) {
  problems.push(`${where} contains the version literal ${literal[0]}; rebuild with \`npm run build\`, not \`napi build\` alone`)
}

if (problems.length) {
  for (const p of problems) console.error(`version mismatch: ${p}`)
  process.exit(1)
}
console.log(`versions agree: ${expected} (${sources.length} sources${args.tag ? ', tag included' : ''}); ${where} carries none`)
