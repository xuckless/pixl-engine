'use strict'
// The router (Pass 115): code, never a language model, turns a name into
// tools.
//
// A name is what is in the photo (`{ label, subject, intent }`: the user's
// word, or an agent's); this file decides how each name is found, which second, independent finder
// checks it (the cascade's agreement), and its kind (the bars are per kind).
// The table:
//
// - a class word (sky; trees, grass…; water…; hair; face or skin; clothes…)
//   has a named plane. The phrase goes through the text finder (SAM 3) too,
//   and one of the two is kept (B1's table below), the other is its partner;
// - eyes, lips, brows: Face Mesh's outlines (`face_part`);
// - the photo's subject, when no class word names it: the phrase, with
//   U²-Netp's subject plane as its partner;
// - anything else: the phrase alone, with no partner (`unconfirmed` at best).
//
// **Which of the two is kept for a class** (`keep`) is B1's (Pass 115, 300
// COCO-Stuff val2017 images), by a rule written before the data: per class,
// the finder whose median IoU against the truth is higher is kept, and the
// other is its partner. Sky: the phrase (SAM 3 0.885 against DINOv2's plane
// 0.845, n 78); water: the phrase (0.923 against 0.855, n 22, few); vegetation:
// the plane (0.669 against SAM 3's 0.378, n 105: "trees" or "grass" finds one
// instance, not the whole region). The person classes keep the phrase, unmeasured
// by B1 (COCO-Stuff has no hair or skin truth).

const { finder: finderById, FINDERS, FACE_PARTS } = require('./workers')

/** Names of tools, never of things in a photo (0.21's edits, kept as words a phrase may not be). */
const TOOL_WORDS = ['white_balance', 'exposure', 'contrast', 'tone', 'vibrance', 'dehaze', 'sharpen', 'denoise', 'level', 'remove']

/**
 * The classes, in the order they are matched (the first whose words appear in
 * the cleaned label wins). `words` match whole words; a plural is listed.
 */
const CLASSES = Object.freeze([
  { id: 'sky', plane: 'sky', kind: 'stuff', keep: 'phrase', words: ['sky', 'skies', 'clouds', 'cloud'] },
  {
    id: 'vegetation',
    plane: 'vegetation',
    kind: 'stuff',
    keep: 'plane',
    words: ['tree', 'trees', 'grass', 'grassy', 'lawn', 'plant', 'plants', 'foliage', 'vegetation', 'forest', 'bush', 'bushes', 'shrub', 'shrubs', 'hedge', 'leaves', 'woods', 'meadow'],
  },
  { id: 'water', plane: 'water', kind: 'stuff', keep: 'phrase', words: ['water', 'lake', 'sea', 'ocean', 'river', 'creek', 'stream', 'pond', 'waves'] },
  { id: 'hair', plane: 'hair', kind: 'thing', keep: 'phrase', words: ['hair'] },
  { id: 'face_skin', plane: 'face_skin', kind: 'thing', keep: 'phrase', words: ['face', 'faces'] },
  { id: 'body_skin', plane: 'body_skin', kind: 'thing', keep: 'phrase', words: ['skin', 'arms', 'arm', 'hands', 'hand', 'legs'] },
  {
    id: 'clothes',
    plane: 'clothes',
    kind: 'thing',
    keep: 'phrase',
    words: ['clothes', 'clothing', 'shirt', 't-shirt', 'tshirt', 'jacket', 'coat', 'dress', 'suit', 'sweater', 'trousers', 'jeans', 'skirt'],
  },
])

/** Face parts by the words a name may use for them. */
const FACE_WORDS = Object.freeze({ eyes: 'eyes', eye: 'eyes', lips: 'lips', mouth: 'lips', brows: 'brows', eyebrows: 'brows' })

/**
 * Ids a label must not be: a finder's or a worker's (a name of a tool,
 * not a thing), except the finders named after a thing in the photo (sky,
 * vegetation, water, hair, clothes), which are routed as words.
 */
const THING_WORDS = new Set(CLASSES.flatMap((c) => c.words).concat(['vegetation']))
const RESERVED = new Set([...FINDERS.map((f) => f.id), ...TOOL_WORDS, 'global', 'main subject'].filter((id) => !THING_WORDS.has(id)))

/** A label as the router reads it: lower case, `_` and runs of spaces as one space, trimmed. */
function cleanLabel(label) {
  return String(label).toLowerCase().replace(/[_\s]+/g, ' ').trim()
}

/** Whether a label names a tool rather than a thing (`main_subject`, `face_skin`, `exposure`). */
function isReserved(label) {
  const c = cleanLabel(label)
  return RESERVED.has(c) || RESERVED.has(c.replace(/ /g, '_'))
}

function classOf(clean) {
  const words = new Set(clean.split(' '))
  return CLASSES.find((c) => c.words.some((w) => words.has(w))) || null
}

/**
 * A named target, routed: `{ label, intent, subject }` → the ladder's target
 * (`finder`, `prompt`, `box`) and the cascade's `partner`, `partner_prompt`,
 * `kind`, and the ladder's `fallback`, with `route` saying which rule chose
 * them. `null` for a label that names a tool (the caller drops it, reason given).
 */
function route({ label, intent, subject }) {
  if (isReserved(label)) return null
  const clean = cleanLabel(label)
  const base = { label, intent, subject: !!subject, prompt: clean, box: null }
  const words = clean.split(' ')
  const part = words.map((w) => FACE_WORDS[w]).find(Boolean)
  if (part && part in FACE_PARTS) {
    return { ...base, finder: 'face_part', prompt: part, kind: 'thing', partner: null, partner_prompt: null, fallback: null, route: 'face part' }
  }
  const c = classOf(clean)
  if (c) {
    const plane = finderById(c.plane)
    if (c.keep === 'plane') {
      return { ...base, finder: plane.id, prompt: null, kind: c.kind, partner: 'text', partner_prompt: clean, fallback: 'text', route: `class ${c.id}, the plane kept` }
    }
    return { ...base, finder: 'text', kind: c.kind, partner: plane.id, partner_prompt: null, fallback: plane.id, route: `class ${c.id}, the phrase kept` }
  }
  if (subject) return { ...base, finder: 'text', kind: 'thing', partner: 'subject', partner_prompt: null, fallback: 'subject', route: 'the subject' }
  return { ...base, finder: 'text', kind: 'thing', partner: null, partner_prompt: null, fallback: null, route: 'a phrase' }
}

module.exports = { route, cleanLabel, isReserved, CLASSES, FACE_WORDS }
