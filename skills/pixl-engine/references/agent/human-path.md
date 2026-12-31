# The human path: Auto, click-to-select, the checks

Up: [index](index.md). Related: [tools](tools.md) (`find` uses the same finders), [wiring](wiring.md#the-engine-adapter), [segment](../ai/segment.md), [prompt](../ai/prompt.md), [grade](../grade/index.md) (masks).
Full docs: bindings/agent/README.md ("The human path", "The router", "The checks and the ladder"). Example tests: bindings/agent/__test__/golden.test.js (the same masks as 0.21), route.test.js, ladder.test.js; bindings/agent/integration/engine.js (`main`).

`auto()` and `select()` find masks without a language model: code routes each name to its finders, runs a cheapest-first check cascade with a second independent finder, climbs a retry ladder and labels every mask `pass`, `unconfirmed` or `flag`. Don't write your own "is this mask good" heuristics or finder fallbacks: read `status`, `checks` and `attempts`.

## Auto

Use: `auto`, `Proposal`, `SceneObject`, `Dropped`, `NAMED_PLANES`, `PRESENT` (bindings/agent/index.d.ts).

`auto({ engine, phrases, find_timeout_ms, signal })` handles one photo: the named planes it holds (`NAMED_PLANES`: sky, vegetation, water, hair, face, skin, clothes; each kept when it covers more than `PRESENT`, 0.5% of the frame), the subject, then the phrases the user typed. It resolves `{ proposal, plan, dropped }` and proposes masks only: no edits.

```js
const engine = agent.engineAdapter(pixl, adapterOptions)          // wiring.md#the-engine-adapter
const { proposal, plan, dropped } = await agent.auto({ engine, phrases: ['gravel road'], find_timeout_ms: 20_000, signal })
for (const o of proposal.scene.objects) show(o.label, o.mask, o.status) // o.checks, o.attempts say why
```

Traps:
- `engine`, `phrases` and `find_timeout_ms` are required (`[]` and `null` for none; a missing one is a `TypeError`); `signal` is optional.
- `dropped` (a tool's name, a repeat, a plane whose model did not run) never fails the photo: show the reasons, don't treat them as errors.
- 0.22.0 removed `brain`, `judge`, `edits`, `scope`, `notes` and `offsets` from `auto` and `select`: they are ignored, and `auto` answers masks only.

## Select

Use: `select`, `Target`, `RoutedTarget`, `route`, `cleanLabel`, `checkTarget`, `clampBox`, `CLASSES`, `FACE_PARTS` (bindings/agent/index.d.ts).

`select({ engine, target, find_timeout_ms, signal })` handles one target the user named: `{ label, finder, prompt, box, points?, intent, subject }`. A typed word goes through `route({ label, intent, subject })` first, which brings its partner; a click goes to the `point` finder, a box to `box`.

```js
const word = agent.route({ label: 'sky', intent: 'darken', subject: false }) // finder 'text', partner 'sky', kind 'stuff'
const sky = await agent.select({ engine, target: word, find_timeout_ms: 20_000 })
const click = await agent.select({ engine, find_timeout_ms: null,
  target: { label: 'road', finder: 'point', prompt: null, box: null, points: [[0.5, 0.85]], intent: '', subject: false } })
const eyes = await agent.select({ engine, find_timeout_ms: null,
  target: { label: 'eyes', finder: 'face_part', prompt: 'eyes', box: null, intent: 'the eyes', subject: false } }) // two polygons
```

Traps:
- A malformed target is a `TypeError` naming the field; `checkTarget(target)` lists the problems first.
- `route` returns `null` for a label naming a tool (`exposure`, `main subject`, a finder id): drop it with a reason.
- A box running off the frame is clamped (`attempt.box_clamped_from`; `clampBox(box)`); one wholly outside fails its rung.
- `face_part`'s `prompt` is a `FACE_PARTS` key (`eyes`, `lips`, `brows`, `left_eye`, …, `oval`); `left_*` is the subject's left.

## The router

Use: `route`, `CLASSES`, `FINDERS` (bindings/agent/index.d.ts).

The label is cleaned (`cleanLabel`: lower case, `_` to a space, trimmed); the first rule that matches wins. Which finder is kept was measured per class (B1, 300 COCO-Stuff images: the higher median IoU kept, the other its partner).

| The name | Finder kept | Partner | Kind |
|---|---|---|---|
| sky, clouds | the phrase (SAM 3) | DINOv2 sky plane | stuff |
| trees, grass, plants, foliage… | DINOv2 vegetation plane | the phrase | stuff |
| water, lake, sea, river… | the phrase | DINOv2 water plane | stuff |
| hair; face; skin, arms, hands; clothes… | the phrase | the Selfie plane | thing |
| eyes, lips, mouth, brows | Face Mesh outlines (`face_part`) | none | thing |
| the photo's subject | the phrase | U²-Netp subject plane | thing |
| anything else | the phrase | none | thing |

Traps:
- The phrase finder is SAM 3, else EfficientSAM3, whichever you gave a ref for (`refs['sam3']`, `refs['efficientsam3-ev-m']`). With neither, the phrase attempt fails `MissingModel` and the ladder falls back to the plane (in `select`, to SAM 2.1 on the user's box).
- `FINDERS` names each finder's call and model (`segment` with `u2netp`, `dinov2-s-ade`, `selfie-multiclass`; `segment_prompt` with `sam2-1-hiera-tiny`; `faces` with `yunet-2023mar` and `face-mesh-v2`): give the adapter those refs.

## The checks and the ladder

Use: `Check`, `Attempt`, `BARS`, `THRESHOLDS` (bindings/agent/index.d.ts); `MaskMeasure` (src/graph/nodes/pipeline/mask_measure.rs).

The cascade, cheapest first, the first failure ending it: 1 engine (errors, the timeout), 2 shape (`MaskMeasure`: area, components, largest share, holes), 3 confidence (a plane's certainty, SAM's predicted IoU, SAM 3's score), 4 agreement (IoU with the partner's mask), 5 depth edge (a thing, with a depth model). The ladder tries each rung once: the route's finder, a lower threshold (`THRESHOLDS`), SAM on the target's box, the fallback, then flag.

| `status` | Means | Show it as |
|---|---|---|
| `pass` | every check that ran passed and the partner agreed | found |
| `unconfirmed` | nothing failed, nothing independent confirmed it (no partner, it found nothing, or it disagreed) | a suggestion the user accepts |
| `flag` | no rung passed | uncertain |

Traps:
- `unconfirmed` is not "probably fine": on B1's set 37% of bad stuff masks and 65% of bad thing masks end there. Never apply one silently.
- A failed agreement is recorded but does not climb the ladder (it cannot say which mask is wrong). A check that cannot run is `not_run` with its reason, never a pass.
- `BARS` (per kind, `stuff` and `thing`) and `THRESHOLDS` are stated, provisional policy; SAM 2.1's predicted IoU bar (0.7) is unmeasured. Read them, don't tune them per photo.
- An agent wanting a second look calls `find` again with other words; there is no rephrase rung.
