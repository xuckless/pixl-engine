# pixl-engine agent skill

An Agent Skills skill for AI coding agents that build on the PIXL engine
(`@xuckless/pixl-engine`, with `@xuckless/pixl-models` and `@xuckless/pixl-agent`).
Agents have no training data on PIXL, so they guess defaults the engine refuses,
hand-roll colour management, masks and tone maps PIXL already has, and miss the
report that says what happened. The skill makes them state every field, look up
what PIXL already does before writing code, and read the report.

`SKILL.md` is the entry point: the one rule, the capability index and a minimal
call. `references/` holds one folder per topic, each with an `index.md`.
`apis.txt` lists every public name the skill mentions with the file that
defines it, for a check that they all exist.

## Install

- **With the engine:** `@xuckless/pixl-engine` carries the skill as
  `node_modules/@xuckless/pixl-engine/skill/`. Copy or link it into the project
  as `.claude/skills/pixl-engine/` (or the agent's own skills directory), and
  add a line to `AGENTS.md` that points at it.
- **From this repository:** `skills/pixl-engine/` at the tag that matches the
  engine version in your `package.json`.

## Versioning

The skill matches the engine version it ships with: the names and shapes in it
are that release's. After upgrading the engine, reinstall the skill from the
same version.

## Maintaining

Run `node skills/check.mjs` before committing: every relative link and anchor
must resolve, every reference file must link up, and every name in `apis.txt`
must be defined where it says. A reference file past about 150 lines splits
into a folder with an `index.md`.
