'use strict'
// A document made what the engine renders: a `ConvertRequest` holding the
// document's engine fields verbatim, the photo's source and the output the
// call asks for, and the agent's layers as nodes. Nothing is chosen here:
// every field comes from the document, the photo, the output or the host's
// settings.

const { ENGINE_FIELDS } = require('./document')

/** The output fields a call states (a preview, a crop, an export). */
const OUTPUT_FIELDS = Object.freeze(['resize', 'resampler', 'pixel', 'encode', 'metadata', 'dither', 'decode_reduce', 'region'])
/** The host's fields every request carries. */
const HOST_FIELDS = Object.freeze(['threads', 'limits'])

function need(what, value, keys) {
  for (const k of keys) if (!value || value[k] === undefined) throw new TypeError(`compile: ${what}.${k} is required`)
}

/**
 * - `document`: an edit document (document.js).
 * - `photo`: `{ source, input }`, the engine's `Source` and `InputFormat`.
 * - `output`: every one of `OUTPUT_FIELDS` (null where the engine allows).
 * - `host`: every one of `HOST_FIELDS`.
 *
 * Returns `{ convert, layers }`, what `renderPhoto` takes (graph.js). The
 * sink is `Bytes`: a render writes no file; an export the user confirms is
 * the host's to write.
 */
function compile(document, photo, output, host) {
  need('photo', photo, ['source', 'input'])
  need('output', output, OUTPUT_FIELDS)
  need('host', host, HOST_FIELDS)
  const convert = { source: photo.source, input: photo.input, sink: 'Bytes', inspect: null, measure: null }
  for (const f of ENGINE_FIELDS) convert[f] = document[f]
  for (const f of OUTPUT_FIELDS) convert[f] = output[f]
  for (const f of HOST_FIELDS) convert[f] = host[f]
  return { convert, layers: document.layers }
}

module.exports = { compile, OUTPUT_FIELDS, HOST_FIELDS }
