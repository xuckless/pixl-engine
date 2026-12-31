'use strict'
// The agent's tools: `{ name, title, description, input_schema, run(input,
// ctx) }`, no transport and no state. A host registers `toolList()` with its
// MCP server (or its chat) and calls `run(name, input, ctx)` for each call;
// the answer has one shape (answer.js).

const { check } = require('../schema-check')
const { refuse, fromError, forModel } = require('./answer')
const { describePhoto, preview, viewCrop, scopes } = require('./look')
const { listFinders, find, combine, refineMask } = require('./find')
const { listControls, applyEdits, enhance, denoise, upscale, retouch, geometry } = require('./edit')
const { measureMask, compare } = require('./verify')
const { exportProposal } = require('./export')
const { describeProject, readNodes, describeKinds, editProject, importTool, composeTool, renderOutput, exportOutput } = require('./project')

/** The photo's tools, in families: look, find and mask, edit, verify, export. */
const PHOTO = Object.freeze([
  describePhoto,
  preview,
  viewCrop,
  scopes,
  listFinders,
  find,
  combine,
  refineMask,
  listControls,
  applyEdits,
  enhance,
  denoise,
  upscale,
  retouch,
  geometry,
  measureMask,
  compare,
  exportProposal,
])

/** The project's: any graph of the engine, by its nodes. */
const PROJECT = Object.freeze([describeProject, readNodes, describeKinds, editProject, importTool, composeTool, renderOutput, exportOutput])

const SETS = Object.freeze({ photo: PHOTO, project: PROJECT })
const TOOLS = Object.freeze([...PHOTO, ...PROJECT])

const tool = (name) => TOOLS.find((t) => t.name === name) || null

/** What a host registers for `set` ('photo' or 'project'): each tool's name, title, description and input schema. */
const toolList = (set) => SETS[set].map(({ name, title, description, input_schema }) => ({ name, title, description, input_schema }))

/** The schema node at a problem's path, for the valid range or set it states. */
function nodeAt(schema, path) {
  let node = schema
  for (const part of path.split('/').filter(Boolean)) {
    if (!node) return null
    if (node.properties && part in node.properties) node = node.properties[part]
    else if (node.items && /^\d+$/.test(part)) node = node.items
    else return null
  }
  return node
}

function validOf(node) {
  if (!node) return null
  if (node.enum) return node.enum
  if (node.minimum !== undefined || node.maximum !== undefined) return [node.minimum ?? null, node.maximum ?? null]
  return null
}

/**
 * Run tool `name` on `input` with the host's `ctx`. A bad input or an
 * engine refusal comes back as `{ ok: false, error }` naming its field; a
 * host that left out a context key gets a TypeError (its bug, not the
 * agent's), and any other throw is a bug and is not swallowed.
 */
async function run(name, input, ctx) {
  const t = tool(name)
  if (!t) return refuse({ code: 'UnknownTool', field: 'name', message: `no tool "${name}"`, valid: TOOLS.map((x) => x.name) })
  const args = input === undefined || input === null ? {} : input
  const problems = check(t.input_schema, args)
  if (problems.length) {
    const p = problems[0]
    // A missing or unknown field is reported at its object; name the field itself.
    const named = p.message.match(/^(?:is missing|has unknown field) (\w+)$/)
    const at = named ? `${p.path === '/' ? '' : p.path}/${named[1]}` : p.path === '/' ? '' : p.path
    return refuse({ code: 'InvalidInput', field: at ? at.slice(1) : null, message: p.message, valid: named ? null : validOf(nodeAt(t.input_schema, at)) })
  }
  try {
    return await t.run(args, ctx)
  } catch (e) {
    if (e instanceof TypeError && /ctx\./.test(e.message)) throw e
    return fromError(e)
  }
}

module.exports = { TOOLS, tool, toolList, run, forModel }
