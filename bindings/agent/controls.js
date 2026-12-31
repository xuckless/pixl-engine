'use strict'
// The controls: one entry per thing a person moves in Playroom, read from
// the engine's own schema (manifest/engine.schema.json) and its advisory
// hints (`x-pixl`: unit, identity, typical range, step; decision 46, C2), so
// there is one source. `list_controls` serves them; `apply_edits` sets them.
//
// **A hint never refuses** (the engine bounds no op field past finite): a
// value outside `typical` is applied and the answer carries a warning.
//
// Where a control lives in the document's grade: the agent's own layers
// (`agent` for the whole photo, `agent: <mask>` for a named mask's), each
// with two stages, linear light then the look (Playroom's two: the linear
// working space, then Display P3 encoded), each holding at most one op of a
// kind, in a fixed order. Layers the host made (Playroom's) are never
// changed by a control; the agent's sit on top of them.

const schema = require('./manifest/engine.schema.json')

const defs = schema.$defs
const LINEAR = 'LinearWorking'
const LOOK = Object.freeze({ Encoded: { space: 'DisplayP3', intent: 'RelativeColorimetric', black_point_compensation: false } })
/** 18% grey in the look space (sRGB's transfer, which Display P3 shares): a look-stage contrast's pivot. */
const LOOK_GREY = 0.4613

const BAND = { hue: 0, saturation: 0, luminance: 0 }
const RGB0 = { r: 0, g: 0, b: 0 }
const RGB1 = { r: 1, g: 1, b: 1 }
const primary = (pivot) => ({ exposure: 0, lift: RGB0, gamma: RGB1, gain: RGB1, contrast: 1, contrast_pivot: pivot, saturation: 1, hue_shift: 0 })
const bands = (value) => Object.fromEntries(['red', 'orange', 'yellow', 'green', 'aqua', 'blue', 'purple', 'magenta'].map((b) => [b, value]))

/**
 * The grade ops, in the order they run inside a stage, each with its group,
 * its stage and its template: the op at its identity, with Playroom's
 * settings for the fields that have none (a sharpen's radius, a clarity's
 * reach). An op with no template (a LUT, a qualifier, a masked group, a
 * fill) is written whole, as the engine's JSON (`apply_edits`' `put_op`).
 */
const OPS = [
  // linear light
  { op: 'WhiteBalance', group: 'colour', stage: 'linear', template: { temperature_kelvin: 6504, tint: 0 } },
  { op: 'GainBalance', group: 'colour', stage: 'linear', template: { temperature_kelvin: 6504, tint: 0, hold_luminance: true } },
  { op: 'ChannelMixer', group: 'colour', stage: 'linear', template: { red: { r: 1, g: 0, b: 0 }, green: { r: 0, g: 1, b: 0 }, blue: { r: 0, g: 0, b: 1 } } },
  { op: 'Primary', group: 'light', stage: 'linear', only: ['exposure'], template: primary(0.18) },
  { op: 'AddColor', group: 'colour', stage: 'linear', template: null },
  // the look
  { op: 'Denoise', group: 'detail', stage: 'look', template: { luminance: 0, luminance_detail: 0.5, color: 0, color_detail: 0.5, reach: 0.05 } },
  { op: 'Defringe', group: 'detail', stage: 'look', template: null },
  { op: 'Dehaze', group: 'detail', stage: 'look', template: { amount: 0, radius: 0.01, smoothing: null } },
  { op: 'Lut', group: 'colour', stage: 'look', template: null },
  { op: 'Tone', group: 'light', stage: 'look', template: { highlights: 0, shadows: 0, whites: 0, blacks: 0, smoothing: null } },
  { op: 'Primary', group: 'light', stage: 'look', except: ['exposure'], template: primary(LOOK_GREY) },
  { op: 'LumaPrimary', group: 'light', stage: 'look', template: { lift: 0, gamma: 1, gain: 1, mix: 1 } },
  { op: 'Levels', group: 'light', stage: 'look', template: { black: 0, white: 1, gamma: 1 } },
  { op: 'LocalContrast', group: 'detail', stage: 'look', template: { amount: 0, radius: 0.012, midtones: 0.8 } },
  { op: 'ParametricCurve', group: 'light', stage: 'look', template: { shadows: 0, darks: 0, lights: 0, highlights: 0, reach: 'HalfGap', splits: { low: 0.25, mid: 0.5, high: 0.75 } } },
  { op: 'Curves', group: 'light', stage: 'look', template: { master: null, red: null, green: null, blue: null, hue_vs_hue: null, hue_vs_saturation: null, hue_vs_luma: null, luma_vs_saturation: null, saturation_vs_saturation: null, refine_saturation: null } },
  { op: 'HslBands', group: 'colour', stage: 'look', template: { ...bands(BAND), smoothing: null } },
  { op: 'PerceptualHsl', group: 'colour', stage: 'look', template: { ...bands(BAND), smoothing: null } },
  { op: 'SelectiveColor', group: 'colour', stage: 'look', template: null },
  { op: 'Qualifier', group: 'colour', stage: 'look', template: null },
  { op: 'Vibrance', group: 'colour', stage: 'look', template: { amount: 0, skin_protection: 0.6, smoothing: null } },
  { op: 'Density', group: 'colour', stage: 'look', template: { amount: 0, bands: bands(1) } },
  { op: 'ColorGrade', group: 'colour', stage: 'look', template: { shadows: BAND, midtones: BAND, highlights: BAND, global: BAND, blending: 0.5, balance: 0, smoothing: null } },
  { op: 'LogWheels', group: 'colour', stage: 'look', template: { shadow: RGB0, midtone: RGB0, highlight: RGB0, offset: RGB0, low_range: 0.333, high_range: 0.55, transition: 0.05, smoothing: null } },
  { op: 'Cdl', group: 'colour', stage: 'look', template: { slope: RGB1, offset: RGB0, power: RGB1, saturation: 1 } },
  { op: 'GradientMap', group: 'colour', stage: 'look', template: null },
  { op: 'Threshold', group: 'effects', stage: 'look', template: null },
  { op: 'Posterize', group: 'effects', stage: 'look', template: null },
  { op: 'GaussianBlur', group: 'effects', stage: 'look', template: null },
  { op: 'MotionBlur', group: 'effects', stage: 'look', template: { distance: 0, angle_degrees: 0 } },
  { op: 'HighPass', group: 'detail', stage: 'look', template: null },
  { op: 'Sharpen', group: 'detail', stage: 'look', template: { amount: 0, radius: 1, detail: 0.25, masking: 0.5 } },
  { op: 'Vignette', group: 'effects', stage: 'look', template: { amount: 0, midpoint: 0.5, roundness: 0, feather: 0.5, style: { Exposure: { highlights: 0 } }, centre: { x: 0.5, y: 0.5 }, half_size: { x: 0.5, y: 0.5 }, rotation_degrees: 0 } },
  { op: 'Halation', group: 'effects', stage: 'look', template: { amount: 0, color: { r: 1, g: 0.3, b: 0.1 }, radius: 0.01, softness: 0.2, space: 'Srgb', threshold: 0.8 } },
  { op: 'Bloom', group: 'effects', stage: 'look', template: { amount: 0, color: RGB1, radius: 0.02, source: 'All', space: 'Srgb' } },
  { op: 'Fill', group: 'effects', stage: 'look', template: null },
  { op: 'Grain', group: 'effects', stage: 'look', template: { amount: 0, size: 0.0014, roughness: 0.5, seed: 0, chroma: { amount: 0, size: 1.5 }, response: 'Midtones' } },
  { op: 'Masked', group: 'structure', stage: 'look', template: null },
]

/** The structs inside an op whose fields are controls of their own (`hsl_bands.red.hue`). */
const NESTED = new Set(['BandAdjust', 'Wheel', 'CurveSplits', 'ChromaGrain', 'DensityBands', 'AdjustmentSmoothing'])

const snake = (name) => name.replace(/([a-z0-9])([A-Z])/g, '$1_$2').toLowerCase()
const firstSentence = (text) => (text || '').replace(/\s+/g, ' ').replace(/`/g, '').split(/(?<=[.;:])\s/)[0].slice(0, 160)

/** The `properties` of a GradeOp variant: its struct's, or the inline variant's. */
function variantProperties(op) {
  const branch = defs.GradeOp.oneOf.find((b) => b.required && b.required[0] === op)
  if (!branch) throw new Error(`controls: GradeOp has no ${op}`)
  const body = branch.properties[op]
  const ref = body.$ref ? body.$ref.split('/').pop() : null
  return { type: ref || `GradeOp::${op}`, description: branch.description || (ref && defs[ref].description) || '', properties: ref ? defs[ref].properties : body.properties }
}

const refOf = (p) => (p.$ref ? p.$ref.split('/').pop() : p.anyOf ? (p.anyOf.find((x) => x.$ref) || {}).$ref?.split('/').pop() || null : null)

function kindOf(p, hint) {
  if (hint && /^rgb /.test(hint.unit)) return 'rgb'
  if (p.type === 'number' || p.type === 'integer') return 'number'
  if (p.type === 'boolean') return 'boolean'
  if (hint) return hint.unit === 'curve' ? 'curve' : hint.unit === 'choice' ? 'choice' : hint.unit === 'colour' ? 'rgb' : 'json'
  return 'json'
}

/** A control's id: `op.field[.sub]`; the linear Primary's one control is `exposure`. */
const idOf = (entry, path) => (entry.op === 'Primary' && entry.stage === 'linear' ? 'exposure' : [snake(entry.op), ...path].join('.'))

function controlOf(entry, path, p, description) {
  const hint = p['x-pixl'] || null
  return {
    id: idOf(entry, path),
    group: entry.group,
    op: entry.op,
    stage: entry.stage,
    path,
    kind: kindOf(p, hint),
    unit: hint ? hint.unit : null,
    identity: hint ? hint.identity : null,
    typical: hint ? hint.typical : null,
    step: hint ? hint.step : null,
    description: firstSentence(p.description) || firstSentence(description),
    whole_op: entry.template === null,
  }
}

/** Every grade control, in the ops' order. */
function gradeControls() {
  const out = []
  for (const entry of OPS) {
    const { description, properties } = variantProperties(entry.op)
    if (entry.template === null) {
      out.push({ id: snake(entry.op), group: entry.group, op: entry.op, stage: entry.stage, path: [], kind: 'op', unit: null, identity: null, typical: null, step: null, description: firstSentence(description), whole_op: true })
      continue
    }
    for (const [field, p] of Object.entries(properties)) {
      if (entry.only && !entry.only.includes(field)) continue
      if (entry.except && entry.except.includes(field)) continue
      const nested = refOf(p)
      // A nullable struct (a smoothing) is written whole, null or set.
      if (nested && NESTED.has(nested) && !p.anyOf) {
        for (const [sub, q] of Object.entries(defs[nested].properties)) out.push(controlOf(entry, [field, sub], q, p.description))
      } else out.push(controlOf(entry, [field], p, description))
    }
  }
  return out
}

/**
 * The controls outside the grade, each set by its own tool: geometry,
 * the lens, the models, retouch. Their hints come from the same schema.
 */
const TOOL_CONTROLS = [
  { tool: 'geometry', group: 'geometry', type: 'Framing', fields: ['rotate_degrees'] },
  { tool: 'geometry', group: 'geometry', type: 'CropRect', fields: ['x', 'y', 'width', 'height'], prefix: 'crop' },
  { tool: 'geometry', group: 'geometry', type: 'Transform', fields: ['vertical', 'horizontal', 'rotate', 'aspect', 'scale'], prefix: 'upright' },
  { tool: 'geometry', group: 'lens', type: 'Distortion', fields: ['amount'], prefix: 'lens.distortion' },
  { tool: 'geometry', group: 'lens', type: 'Vignetting', fields: ['amount'], prefix: 'lens.vignetting' },
  { tool: 'geometry', group: 'lens', type: 'LateralCa', fields: ['amount'], prefix: 'lens.lateral_ca' },
  { tool: 'enhance', group: 'ai', type: 'EnhancerRef', fields: ['strength'], prefix: 'enhance' },
  { tool: 'denoise', group: 'ai', type: 'EnhancerRef', fields: ['strength'], prefix: 'denoise' },
  { tool: 'upscale', group: 'ai', type: 'UpscalerRef', fields: ['scale'], prefix: 'upscale' },
  { tool: 'retouch', group: 'retouch', type: 'Spot', fields: ['opacity'], prefix: 'heal' },
  { tool: 'retouch', group: 'retouch', type: 'AiRemove', fields: ['opacity'], prefix: 'remove' },
]

function toolControls() {
  const out = []
  for (const t of TOOL_CONTROLS) {
    for (const field of t.fields) {
      const p = defs[t.type].properties[field]
      const hint = p['x-pixl'] || null
      out.push({
        id: `${t.prefix || snake(t.type)}.${field}`,
        group: t.group,
        tool: t.tool,
        kind: 'number',
        unit: hint ? hint.unit : null,
        identity: hint ? hint.identity : null,
        typical: hint ? hint.typical : null,
        step: hint ? hint.step : null,
        description: firstSentence(p.description),
      })
    }
  }
  return out
}

let cached = null
/** The whole catalogue: the grade's controls, then the tools'. */
function catalogue() {
  if (!cached) cached = Object.freeze([...gradeControls(), ...toolControls()].map(Object.freeze))
  return cached
}

const GROUPS = Object.freeze(['light', 'colour', 'detail', 'effects', 'structure', 'geometry', 'lens', 'ai', 'retouch'])

/** The control `id` (a grade control or a tool's), or null. */
function control(id) {
  return catalogue().find((c) => c.id === id) || null
}

/** The OPS entry for a whole op `op` written into `stage` ('linear' | 'look'), or null. */
function opEntry(op, stage) {
  return OPS.find((e) => e.op === op && e.stage === stage) || OPS.find((e) => e.op === op && !e.only && !e.except) || null
}

const spaceOf = (stage) => (stage === 'linear' ? LINEAR : LOOK)

module.exports = { catalogue, control, OPS, GROUPS, LINEAR, LOOK, LOOK_GREY, spaceOf, opEntry, snake }
