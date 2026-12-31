#!/usr/bin/env node
// After `napi artifacts` has moved each .node into its npm/<platform> package,
// copy the shared libraries that were staged beside it (by
// bundle-shared-libs.mjs on the build host) into the same package and list
// them in its `files`, so the published package is self-contained.
//
//   node scripts/attach-artifacts.mjs --artifacts artifacts --npm-dir npm
//
// Also copies the .node itself when `napi artifacts` has not already done so.

import { copyFileSync, existsSync, readdirSync, readFileSync, statSync, writeFileSync } from 'node:fs'
import { join, resolve } from 'node:path'

const args = Object.fromEntries(
  process.argv.slice(2).map((a, i, all) => (a.startsWith('--') ? [a.slice(2), all[i + 1]] : [])).filter((x) => x.length),
)
const artifacts = resolve(args.artifacts ?? 'artifacts')
const npmDir = resolve(args['npm-dir'] ?? 'npm')

const platforms = readdirSync(npmDir)
  .map((d) => join(npmDir, d))
  .filter((d) => statSync(d).isDirectory() && existsSync(join(d, 'package.json')))

for (const dir of readdirSync(artifacts)) {
  const src = join(artifacts, dir)
  if (!statSync(src).isDirectory()) continue
  const files = readdirSync(src)
  const node = files.find((f) => f.endsWith('.node'))
  if (!node) continue
  const target = platforms.find((p) => {
    const pkg = JSON.parse(readFileSync(join(p, 'package.json'), 'utf8'))
    return (pkg.files ?? []).includes(node) || existsSync(join(p, node))
  })
  if (!target) throw new Error(`no npm platform package holds ${node}`)
  // `napi artifacts` normally moves the .node here first; copy it ourselves
  // when it has not, so the layout does not depend on that step.
  if (!existsSync(join(target, node))) copyFileSync(join(src, node), join(target, node))
  const extras = files.filter((f) => f !== node)
  for (const f of extras) copyFileSync(join(src, f), join(target, f))
  const pkgPath = join(target, 'package.json')
  const pkg = JSON.parse(readFileSync(pkgPath, 'utf8'))
  pkg.files = [...new Set([...(pkg.files ?? []), node, ...extras])]
  pkg.repository ??= { type: 'git', url: 'git+https://github.com/xuckless/pixl-engine.git' }
  pkg.publishConfig ??= { registry: 'https://npm.pkg.github.com', access: 'restricted' }
  writeFileSync(pkgPath, JSON.stringify(pkg, null, 2) + '\n')
  console.log(`${target}: ${node}${extras.length ? ' + ' + extras.join(', ') : ''}`)
}
