'use strict'
// Whether the addon that loaded is the release this package is. The generated
// loader (index.js) tries a `pixl-engine.<platform>.node` sitting beside it
// before the installed platform package, never checks that file's version,
// and only compares package.json files when NAPI_RS_ENFORCE_VERSION_CHECK is
// set. The compiled addon states the versions it was built from, so this
// compares those — what will actually run — with package.json.

const { readdirSync } = require('node:fs')

/**
 * `null` when the addon matches, else `{ message, detail }` naming what was
 * found and where to look. `binding` is `null` for an addon from before
 * `bindingVersion()` existed; `platform` is `<process.platform>-<process.arch>`,
 * the prefix of the local build the loader would try on this machine;
 * `commit` is `buildInfo().commit` (E69), `null` for an addon without it.
 */
function versionProblem({ engine, binding, expected, dir, env, platform, commit = null }) {
  if (engine === expected && binding === expected) return null
  if (env.PIXL_ALLOW_VERSION_MISMATCH === '1') return null

  let local = []
  try {
    const prefix = `pixl-engine.${platform}`
    local = readdirSync(dir).filter((f) => f.startsWith(prefix) && f.endsWith('.node'))
  } catch {
    // An unreadable directory only costs the hint.
  }
  const override = env.NAPI_RS_NATIVE_LIBRARY_PATH
  const hint = override
    ? `NAPI_RS_NATIVE_LIBRARY_PATH points at ${override}, which was built from another release`
    : local.length
      ? `a local build sits beside lib.js (${local.join(', ')}) and is loaded before the installed platform package; delete it or rebuild`
      : 'the installed platform package is from another release; reinstall dependencies'
  const built = `engine ${engine}, binding ${binding ?? '(none: built before bindingVersion existed)'}${commit ? `, commit ${commit}` : ''}`
  return {
    message: `the compiled addon is ${built}, but this package is ${expected}: ${hint}. Set PIXL_ALLOW_VERSION_MISMATCH=1 to load it anyway.`,
    detail: { expected, engine, binding, commit, local, override: override ?? null },
  }
}

module.exports = { versionProblem }
