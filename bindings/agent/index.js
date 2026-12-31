'use strict'
// @xuckless/pixl-agent: the engine's two paths, one package.
//
// - The agent path: `TOOLS`, plain handlers with no transport and no state,
//   which a host wraps in its MCP server or its chat (`run(name, input, ctx)`).
//   An agent edits the document (document.js), the engine's own JSON.
// - The human path: `auto()` and `select()`, the finders behind Auto and
//   click-to-select, as 0.19.2–0.21 gave them without a brain.
//
// Nothing is applied and nothing is kept between calls. README.md has the
// host's guide.

const { auto, select, NAMED_PLANES, PRESENT } = require('./auto')
const { engineAdapter } = require('./engine')
const { route, cleanLabel, CLASSES } = require('./route')
const { checkTarget } = require('./target')
const { notesFor } = require('./feedback')
const { BARS } = require('./checks')
const { clampBox } = require('./ladder')
const { FINDERS, FACE_PARTS, THRESHOLDS } = require('./workers')
const { check: checkSchema } = require('./schema-check')
const { newDocument, checkDocument, ENGINE_FIELDS } = require('./document')
const { compile } = require('./compile')
const { renderPhoto, photoEmbedding, layerEdits } = require('./graph')
const { catalogue, control } = require('./controls')
const { applyToProject, undoInProject, renderProject } = require('./project')
const { TOOLS, tool, run, toolList, forModel } = require('./tools')

module.exports = {
  // the agent path
  TOOLS,
  tool,
  run,
  toolList,
  forModel,
  newDocument,
  checkDocument,
  ENGINE_FIELDS,
  compile,
  layerEdits,
  applyToProject,
  undoInProject,
  renderProject,
  catalogue,
  control,
  // the human path
  auto,
  select,
  NAMED_PLANES,
  PRESENT,
  // the engine
  engineAdapter,
  renderPhoto,
  photoEmbedding,
  // routing
  route,
  cleanLabel,
  CLASSES,
  checkTarget,
  clampBox,
  checkSchema,
  // the user's notes
  notesFor,
  // the stated policy, provisional
  BARS,
  THRESHOLDS,
  FINDERS,
  FACE_PARTS,
}
