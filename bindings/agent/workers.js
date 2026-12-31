'use strict'
// The workers: the finders (how a target's mask is made), with what code runs
// for each.
//
// Every engine type and field named below is checked against
// manifest/engine.schema.json, which the engine's types generate (`cargo run
// --example schema --features schema`), so a renamed field fails a test
// rather than a proposal.
//
// Finders name the roster's ids (`@xuckless/pixl-models`); the host loads the
// sessions and fills the refs. A finder whose model the host has not given is a
// flag on that target, never a fallback chosen at run time.

/**
 * Finders: how a target's mask is made.
 * - `call`: the engine call; `model`: the roster id; `plane`: the plane name the
 *   roster's ref gives (segment only).
 * - `fallback`: the finder the ladder's fifth rung tries, stated here, never
 *   chosen (a routed target states its own, route.js).
 * - `kind`: 'stuff' (sky, grass, water: no one outline, many pieces) or
 *   'thing' (one object); the cascade's bars are per kind (checks.js). The
 *   text finder's kind is the route's.
 */
const FINDERS = [
  { id: 'subject', call: 'segment', model: 'u2netp', plane: 'subject', fallback: null, kind: 'thing' },
  { id: 'sky', call: 'segment', model: 'dinov2-s-ade', plane: 'sky', fallback: null, kind: 'stuff' },
  { id: 'vegetation', call: 'segment', model: 'dinov2-s-ade', plane: 'vegetation', fallback: null, kind: 'stuff' },
  { id: 'water', call: 'segment', model: 'dinov2-s-ade', plane: 'water', fallback: null, kind: 'stuff' },
  { id: 'hair', call: 'segment', model: 'selfie-multiclass', plane: 'hair', fallback: null, kind: 'thing' },
  { id: 'face_skin', call: 'segment', model: 'selfie-multiclass', plane: 'face_skin', fallback: null, kind: 'thing' },
  { id: 'body_skin', call: 'segment', model: 'selfie-multiclass', plane: 'body_skin', fallback: null, kind: 'thing' },
  { id: 'clothes', call: 'segment', model: 'selfie-multiclass', plane: 'clothes', fallback: null, kind: 'thing' },
  // Any noun by text: SAM 3 (the phrase model, 0.19.1), else
  // EfficientSAM3, whichever the host gave a ref for, in this order. Both
  // are on-demand downloads.
  { id: 'text', call: 'segment_concept', model: null, models: ['sam3', 'efficientsam3-ev-m'], plane: null, fallback: 'subject', kind: 'thing' },
  // A box the user drew, or the ladder's box rung.
  { id: 'box', call: 'segment_prompt', model: 'sam2-1-hiera-tiny', plane: null, fallback: null, kind: 'thing' },
  // Clicks on the thing (`points`, fractions of the frame, each a foreground click).
  { id: 'point', call: 'segment_prompt', model: 'sam2-1-hiera-tiny', plane: null, fallback: null, kind: 'thing' },
  // A face's part as Face Mesh outlines it (the prompt names it, FACE_PARTS);
  // every face found, as polygons. Brows are beta; blink is unmeasured.
  { id: 'face_part', call: 'faces', model: 'face-mesh-v2', detector: 'yunet-2023mar', plane: null, fallback: null, kind: 'thing' },
]

/** What a `face_part` target's prompt may name: `faces`' outlines, or a pair. `left` is the subject's left. */
const FACE_PARTS = Object.freeze({
  left_eye: ['left_eye'],
  right_eye: ['right_eye'],
  eyes: ['left_eye', 'right_eye'],
  left_brow: ['left_brow'],
  right_brow: ['right_brow'],
  brows: ['left_brow', 'right_brow'],
  lips: ['lips'],
  inner_mouth: ['inner_mouth'],
  oval: ['oval'],
})

/** The depth plane the cascade's fifth check reads, when the host gives it. */
const DEPTH = { call: 'segment', model: 'depth-anything-v2-small', plane: 'depth' }

/** The thresholds per finder call: the first, then the lower one. Provisional (Pass 101). */
const THRESHOLDS = Object.freeze({ segment: [0.5, 0.35], segment_prompt: [0.5, 0.35], segment_concept: [0.5, 0.3], faces: [null, null] })

const finder = (id) => FINDERS.find((f) => f.id === id) || null
module.exports = { FINDERS, FACE_PARTS, DEPTH, THRESHOLDS, finder }
