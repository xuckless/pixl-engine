'use strict'
// Every tool's answer has one shape:
//
//   { ok: true, summary, data, document, project, changed, preview, files, next, warnings }
//   { ok: false, error: { code, field, message, valid }, next }
//
// - `summary`: one sentence an agent can repeat to the user.
// - `data`: the tool's own facts (a photo's description, a mask's status).
// - `document`: the new document, only when the call changed it; `changed`
//   lists what it changed: a JSON pointer into the document, or
//   `nodes[<uid>]/…` for a layer, by its UID. `project` is the same for a
//   project's tool: the new `{ graph, resources }`, with `data.undo` to go back.
// - `preview`: `{ image, mime }` when asked for or when the call is about how
//   the photo looks; `files`: every file written into the host's `workdir`.
// - `next`: one to three suggested calls, `{ tool, why }`.
// - A refusal is the engine's, translated, never softened: `PixlError`'s code
//   and field, or the tool input's field, with the valid range or set where
//   one is stated.

/** A success. Only the fields given are set; the rest are empty. */
function ok({ summary, data = null, document = null, project = null, changed = [], preview = null, files = [], next = [], warnings = [] }) {
  if (typeof summary !== 'string' || !summary) throw new TypeError('ok: summary is required')
  return { ok: true, summary, data, document, project, changed, preview, files, next, warnings }
}

/** A refusal by field. */
function refuse({ code, field = null, message, valid = null, next = [] }) {
  return { ok: false, error: { code, field, message, valid }, next }
}

/** Thrown inside a tool for a refusal by field; `run` turns it into one. */
class Refusal extends Error {
  constructor(code, field, message, valid = null) {
    super(message)
    this.name = 'Refusal'
    this.code = code
    this.field = field
    this.valid = valid
  }
}

/**
 * The request field a variant without a `field` is wholly about
 * (docs/agent/refusals.md); the rest name a stage, an operation or nothing.
 */
const ABOUT = Object.freeze({ FormatMismatch: 'input', EncoderUnavailable: 'encode', Encode: 'encode', Metadata: 'metadata' })

/**
 * The engine's error (the binding's `PixlError`: `code`, `message`, `detail`
 * as `{ [code]: { field, … } }`) as a refusal, its field kept. Anything that
 * is not the engine's is rethrown: a bug is never an answer.
 */
function fromError(e) {
  if (e instanceof Refusal) return refuse({ code: e.code, field: e.field, message: e.message, valid: e.valid })
  if (e && e.name === 'PixlError') {
    const inner = e.detail && typeof e.detail === 'object' ? Object.values(e.detail)[0] : null
    const named = inner && typeof inner === 'object' && typeof inner.field === 'string' ? inner.field : null
    return refuse({ code: e.code, field: named ?? ABOUT[e.code] ?? null, message: e.message })
  }
  if (e && e.code === 'MissingModel') return refuse({ code: 'MissingModel', field: 'model', message: e.message })
  throw e
}

/**
 * What of an answer goes to the language model (the rest stays on the
 * device): `{ text, images }`. The text is the answer as
 * JSON without `document` and `project` (the host keeps them), `files` (local
 * paths) and `data.request`, `data.edits` and `data.undo` (what the host runs; the request names the
 * source); every other
 * occurrence of the photo's path or the workdir reads `<photo>` or
 * `<workdir>`. `images` are the previews, base64, each `{ data, mimeType }`.
 */
function forModel(answer, ctx) {
  const { document, project, files, preview, ...rest } = answer
  if (rest.data && typeof rest.data === 'object' && !Array.isArray(rest.data)) {
    const { request, edits, undo, ...data } = rest.data
    rest.data = data
  }
  if (preview) rest.previews = Array.isArray(preview) ? preview.length : 1
  const hide = []
  const source = ctx && ctx.photo && ctx.photo.source
  if (source && typeof source.Path === 'string') hide.push([source.Path, '<photo>'])
  if (ctx && typeof ctx.workdir === 'string') hide.push([ctx.workdir, '<workdir>'])
  let text = JSON.stringify(rest)
  for (const [from, to] of hide) text = text.split(JSON.stringify(from).slice(1, -1)).join(to)
  const images = (preview ? (Array.isArray(preview) ? preview : [preview]) : []).map((p) => ({ data: Buffer.from(p.image).toString('base64'), mimeType: p.mime }))
  return { text, images }
}

module.exports = { ok, refuse, Refusal, fromError, forModel }
