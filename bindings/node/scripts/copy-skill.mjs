#!/usr/bin/env node
// Copy the agent skill (skills/pixl-engine/ at the repo root) into this
// package as skill/, so every host that installs @xuckless/pixl-engine gets
// the skill that matches its engine version. Runs as `prepack`, so
// `npm publish` and `npm pack` (and their dry runs) carry it; skill/ is
// git-ignored here. The checker's names list (apis.txt) ships too.
//
//   node scripts/copy-skill.mjs

import { cpSync, existsSync, rmSync } from 'node:fs'
import { dirname, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

const here = dirname(fileURLToPath(import.meta.url))
const from = resolve(here, '../../../skills/pixl-engine')
const to = resolve(here, '../skill')
if (!existsSync(resolve(from, 'SKILL.md'))) {
  console.error(`copy-skill: no SKILL.md in ${from}`)
  process.exit(1)
}
rmSync(to, { recursive: true, force: true })
cpSync(from, to, { recursive: true, filter: (p) => !/\/\.apis-[A-Z]\.txt$/.test(p) && !p.endsWith('/check.mjs') })
console.log(`copy-skill: ${from} -> ${to}`)
