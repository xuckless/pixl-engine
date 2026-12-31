'use strict'
// The models PIXL ships, as data (roster.json), and where an installed one is.
//
// Each model is its own npm package, @xuckless/pixl-model-<id>, versioned by
// its content; this package is released in step with the engine and says
// which version of each it was tested with. Nothing here loads a model or
// picks one: `ref()` hands back the engine's own request type (an UpscalerRef,
// an EnhancerRef or a ClassSegmenter, as JSON) for the host to put in a
// request.

const fs = require('node:fs')
const path = require('node:path')
const roster = require('./roster.json')

class PixlModelsError extends Error {
  constructor(code, message, detail) {
    super(message)
    this.name = 'PixlModelsError'
    this.code = code
    this.detail = detail
  }
}

const onDemandList = () => roster.on_demand ?? []

function entry(id) {
  const m = roster.models.find((x) => x.id === id && x.ship) ?? onDemandList().find((x) => x.id === id)
  if (!m) {
    throw new PixlModelsError('UnknownModel', `no shipped or on-demand model is called ${id}`, {
      ids: roster.models.filter((x) => x.ship).map((x) => x.id),
      on_demand: onDemandList().map((x) => x.id),
    })
  }
  return m
}

const isOnDemand = (m) => onDemandList().includes(m)

const packageName = (id) => `@xuckless/pixl-model-${id}`

// An entry's files with each support file (a tokenizer's vocabulary) resolved
// from `support`: name, sha256 and bytes for every file a host must have.
function files(m) {
  return m.files.map((f) => {
    if (!f.support) return f
    const s = roster.support.find((x) => x.name === f.name)
    return { name: s.name, url: s.url, sha256: s.sha256, bytes: s.bytes, support: true }
  })
}

// The SAM License's clauses a redistribution must honour, quoted from the
// licence text itself (1.b.i: the copy of the Agreement; 1.b.v: Trade
// Controls), never paraphrased.
function samClauses() {
  const text = fs.readFileSync(path.join(__dirname, 'licences', 'sam3.txt'), 'utf8')
  return text.split('\n').filter((l) => /^(i\. Distribution|v\. You are not the target)/.test(l.trim()))
}

/**
 * The NOTICE for model `m`: its title, licences and holder, upstream, the
 * training-data caveat, what PIXL measured, and every file's size and
 * SHA-256; for a model under the SAM License, the Agreement's redistribution
 * clauses quoted.
 */
function notice(m) {
  const all = files(m)
  const sam = m.licence.spdx.includes('LicenseRef-SAM-License')
  return [
    `# ${m.title}`,
    '',
    `Weights: ${m.licence.spdx}, ${m.licence.holder}. Upstream ${m.upstream.repo}${m.upstream.commit ? ` at ${m.upstream.commit}` : ''}.`,
    `ONNX: ${m.upstream.onnx}.`,
    '',
    `Licence texts: LICENSE (${m.licence.text})${m.licence.also ? `, LICENSE-${m.licence.also.replace(/\.txt$/, '')} (${m.licence.also})` : ''}.`,
    ...(sam
      ? [
          '',
          'The SAM License travels with these files. Its redistribution clauses, as written:',
          '',
          ...samClauses().flatMap((l, i) => (i ? ['>', `> ${l.trim()}`] : [`> ${l.trim()}`])),
        ]
      : []),
    '',
    `Training data and terms: ${m.caveat}`,
    '',
    `Measured by pixl-engine's tests: ${m.measured}`,
    '',
    ...all.map((f) => `- \`${f.name}\` ${f.bytes} bytes, sha256 \`${f.sha256}\``),
    '',
  ].join('\n')
}

/**
 * The models offered as downloads, never bundled (the roster's `on_demand`):
 * each with every file a host must fetch (support files resolved), `bytes`
 * in total, its licence texts' paths and its NOTICE text. `hosted` on a file
 * is where to download it (PIXL's exports on Hugging Face, pinned to a
 * commit), or `null` while it is not hosted.
 */
function onDemand() {
  return onDemandList().map((m) => {
    const all = files(m)
    const texts = [{ name: 'LICENSE', path: path.join(__dirname, 'licences', m.licence.text) }]
    if (m.licence.also) {
      texts.push({ name: `LICENSE-${m.licence.also.replace(/\.txt$/, '')}`, path: path.join(__dirname, 'licences', m.licence.also) })
    }
    return { ...m, files: all, bytes: all.reduce((n, f) => n + f.bytes, 0), licence_texts: texts, notice: notice(m) }
  })
}

/** Every shipped model: what it is, its package and version, files, licence and provenance, and its ref. */
function manifest() {
  return roster.models
    .filter((m) => m.ship)
    .map((m) => ({ ...m, package: packageName(m.id) }))
}

/**
 * The directory holding model `id`'s files: `options.dir` when given (a host
 * that keeps models elsewhere), else the installed package — which must be the
 * version this manifest names. Inside an Electron `app.asar` it points into
 * `app.asar.unpacked`, where ONNX Runtime can open the file.
 */
function directory(id, options = {}) {
  const m = entry(id)
  if (options.dir) return path.resolve(options.dir)
  if (isOnDemand(m)) {
    throw new PixlModelsError(
      'OnDemandModelNeedsDir',
      `${id} is downloaded on demand, not installed as a package: pass { dir } where your download put its files`,
      { id, files: files(m).map((f) => f.name) },
    )
  }
  const name = packageName(id)
  let pkgPath
  try {
    pkgPath = require.resolve(`${name}/package.json`, options.paths ? { paths: options.paths } : undefined)
  } catch {
    throw new PixlModelsError('ModelNotInstalled', `${name}@${m.version} is not installed`, { package: name, version: m.version })
  }
  const pkg = JSON.parse(fs.readFileSync(pkgPath, 'utf8'))
  if (pkg.version !== m.version) {
    throw new PixlModelsError(
      'ModelVersionMismatch',
      `${name} is ${pkg.version}, and this manifest was tested with ${m.version}`,
      { package: name, installed: pkg.version, expected: m.version },
    )
  }
  let dir = path.dirname(pkgPath)
  const asar = `app.asar${path.sep}`
  if (dir.includes(asar)) dir = dir.replace(asar, `app.asar.unpacked${path.sep}`)
  return dir
}

/** The absolute path of `file` (the entry's first file by default) of model `id`. */
function modelPath(id, file, options = {}) {
  const m = entry(id)
  const name = file ?? m.files[0].name
  if (!m.files.some((f) => f.name === name)) {
    throw new PixlModelsError('UnknownFile', `${id} has no file ${name}`, { files: m.files.map((f) => f.name) })
  }
  return path.join(directory(id, options), name)
}

/**
 * Model `id`'s ref, filled: every `{ $file }` made a path, every `{ $host }`
 * the value `host` gives for that key (`runtime_library`, `provider`,
 * `session`, and per model `noise` or `quality`). A missing host value is an
 * error naming it, never a default.
 */
function ref(id, host, options = {}) {
  const m = entry(id)
  const fill = (v, at) => {
    if (Array.isArray(v)) return v.map((x, i) => fill(x, `${at}[${i}]`))
    if (v && typeof v === 'object') {
      const keys = Object.keys(v)
      if (keys.length === 1 && keys[0] === '$file') return modelPath(id, v.$file, options)
      if (keys.length === 1 && keys[0] === '$host') {
        if (!host || host[v.$host] === undefined) {
          throw new PixlModelsError('MissingHostValue', `${id} needs host.${v.$host} (${roster.host[v.$host]}) at ${at}`, {
            key: v.$host,
            at,
          })
        }
        return host[v.$host]
      }
      return Object.fromEntries(keys.map((k) => [k, fill(v[k], `${at}.${k}`)]))
    }
    return v
  }
  return fill(m.ref, 'ref')
}

module.exports = {
  PixlModelsError,
  dir: __dirname,
  manifest,
  onDemand,
  notice,
  directory,
  path: modelPath,
  ref,
}
