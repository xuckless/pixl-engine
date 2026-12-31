#!/usr/bin/env node
// Point the main package at its platform packages. Run right before
// `npm publish`; the result is deliberately not committed, because npm ci
// would then need those packages resolvable from GitHub Packages just to
// verify the lockfile. (This is the part of `napi prepublish` we keep.)
//
//   node scripts/set-optional-deps.mjs [--npm-dir npm]

import { existsSync, readdirSync, readFileSync, writeFileSync } from 'node:fs'
import { join, resolve } from 'node:path'

const args = Object.fromEntries(
  process.argv.slice(2).map((a, i, all) => (a.startsWith('--') ? [a.slice(2), all[i + 1]] : [])).filter((x) => x.length),
)
const npmDir = resolve(args['npm-dir'] ?? 'npm')
const rootPath = resolve('package.json')
const root = JSON.parse(readFileSync(rootPath, 'utf8'))

const optional = {}
for (const dir of readdirSync(npmDir)) {
  const pkgPath = join(npmDir, dir, 'package.json')
  if (!existsSync(pkgPath)) continue
  const pkg = JSON.parse(readFileSync(pkgPath, 'utf8'))
  if (pkg.version !== root.version) throw new Error(`${pkg.name} is ${pkg.version}, main package is ${root.version}`)
  optional[pkg.name] = pkg.version
}
if (!Object.keys(optional).length) throw new Error(`no platform packages under ${npmDir}`)
root.optionalDependencies = optional
writeFileSync(rootPath, JSON.stringify(root, null, 2) + '\n')
console.log('optionalDependencies:', Object.keys(optional).join(', '))
