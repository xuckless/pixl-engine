#!/usr/bin/env node
// Checks the agent skills under skills/: every relative link in every .md
// resolves (the file, and the #anchor when there is one), every reference
// file links up, and every name in a skill's apis.txt is defined in the file
// it names. Run before committing a change to a skill.
//
//   node skills/check.mjs [skills/pixl-engine]

import { existsSync, readFileSync, readdirSync, statSync } from 'node:fs'
import { dirname, join, relative, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

const repo = resolve(dirname(fileURLToPath(import.meta.url)), '..')
const roots = process.argv.length > 2 ? process.argv.slice(2).map((p) => resolve(p)) : [resolve(repo, 'skills/pixl-engine')]
const problems = []

const walk = (dir) => readdirSync(dir).flatMap((n) => {
  const p = join(dir, n)
  return statSync(p).isDirectory() ? walk(p) : [p]
})

// GitHub's heading anchors: lower case, punctuation dropped, spaces to '-'.
const slug = (h) => h.trim().toLowerCase().replace(/<[^>]+>/g, '').replace(/[^\p{L}\p{N} _-]/gu, '').replace(/ /g, '-')
const anchors = new Map()
const anchorsOf = (file) => {
  if (!anchors.has(file)) {
    const seen = new Map()
    const set = new Set()
    let fence = false
    for (const line of readFileSync(file, 'utf8').split('\n')) {
      if (/^\s*```/.test(line)) fence = !fence
      const m = !fence && /^#{1,6}\s+(.*)$/.exec(line)
      if (!m) continue
      const base = slug(m[1])
      const n = seen.get(base) ?? 0
      seen.set(base, n + 1)
      set.add(n ? `${base}-${n}` : base)
    }
    anchors.set(file, set)
  }
  return anchors.get(file)
}

for (const root of roots) {
  const files = walk(root).filter((f) => f.endsWith('.md'))
  for (const file of files) {
    const rel = relative(repo, file)
    const text = readFileSync(file, 'utf8').replace(/```[\s\S]*?```/g, '')
    for (const [, target] of text.matchAll(/\]\(([^)\s]+)\)/g)) {
      if (/^(https?:|mailto:)/.test(target)) continue
      const [path, anchor] = target.split('#')
      const dest = path ? resolve(dirname(file), path) : file
      if (!existsSync(dest)) { problems.push(`${rel}: no file ${target}`); continue }
      if (anchor && dest.endsWith('.md') && !anchorsOf(dest).has(anchor)) problems.push(`${rel}: no anchor ${target}`)
    }
    const isRef = rel.includes('/references/')
    if (isRef && !/(^|\n)Up: \[/.test(text)) problems.push(`${rel}: no "Up:" link`)
    const lines = readFileSync(file, 'utf8').split('\n').length
    if (isRef && lines > 200) problems.push(`${rel}: ${lines} lines; split it into a folder`)
  }
  const apis = join(root, 'apis.txt')
  if (existsSync(apis)) {
    for (const line of readFileSync(apis, 'utf8').split('\n')) {
      if (!line.trim() || line.startsWith('#')) continue
      const [name, where] = line.split('\t')
      const src = resolve(repo, where ?? '')
      if (!where || !existsSync(src)) { problems.push(`apis.txt: ${name}: no file ${where}`); continue }
      const re = new RegExp(`(^|[^A-Za-z0-9_])${name.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}([^A-Za-z0-9_]|$)`)
      if (!re.test(readFileSync(src, 'utf8'))) problems.push(`apis.txt: ${name} not found in ${where}`)
    }
  }
}

if (problems.length) {
  console.error(problems.join('\n'))
  console.error(`\n${problems.length} problem(s)`)
  process.exit(1)
}
console.log(`skills ok: ${roots.map((r) => relative(repo, r)).join(', ')}`)
