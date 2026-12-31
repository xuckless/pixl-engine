# @xuckless/pixl-agent

PIXL's two paths over one engine, in one package:

- **The agent path:** the edit document (the engine's own JSON) and the
  tools a language model edits it with: look, find and mask, edit, verify,
  export. A host wraps them in its MCP server or its chat.
- **The human path:** `auto()` and `select()`, the finders behind Auto and
  click-to-select, as 0.19.2–0.21 gave them without a brain.

**Nothing is applied and nothing is kept between calls.** The source is never
touched and no output file is written; an export is a proposal the host shows
the user. Batching, concurrency, progress and storage are the host's.

> **0.22.0 renames `@xuckless/pixl-auto` to `@xuckless/pixl-agent` and removes
> the brain** (decision 45: Gemma dropped; the brain is a cloud model over
> MCP). `LocalServerBrain`, `startLocalServer`, `CallbackBrain`,
> `CloudBrain`, `ScriptedBrain`, `BrainError`, `toolSchemas`, the pins
> (`pins`, `brainUrl`, `runtimeUrl`, `verify`), `planSchema`, `checkPlan`,
> `nameSchema`, `checkNames`, `editsSchema`, `checkEdits` and
> `workersForPrompt` are gone; `auto()` and `select()` lose `brain`, `judge`
> and `edits`. **The unused edit code goes too** (decision 47):
> `requestPatch`, `buildProposal`, `planSeries`, `EDITS`, `LEVEL`,
> `applyOffsets`, `observe` and `mergeOffsets`; `auto()` takes no `scope`,
> `notes` or `offsets` and answers masks only.

## The edit document

**What an agent edits is the engine's own JSON** (`document.js`): the
look-bearing fields of a `ConvertRequest`, verbatim as the engine's serde
writes them (null for `None`), the agent's layers as nodes of the engine's
graph, and the named masks:

```js
{ version: 2,
  raw, color, lens, framing, retouch, grade, enhance, upscaler,
  output_sharpen, hdr, sdr, gain_map, overlays,
  layers: [ /* the agent's, as graph nodes */ ],
  masks: { [name]: { mask, kind, file, status, found_by, checks, area, bounds } } }
```

- `newDocument({ color, …any other field })` starts one: `color` is
  required (the engine has no default `ColorPolicy`); a field not given is
  null. `checkDocument(doc)` lists every problem, each engine field against
  the engine's schema. `manifest/engine.schema.json` is generated: it is older
  than the graph API until the next build writes it again.
- **You store the document and its history** (undo is a stack of
  documents). A tool takes one in and answers a new one; the one it was given
  is never changed. A raster mask's plane is a PNG the tool wrote into your
  `workdir`; the answer's `files` lists it; keep it with the document.
- `compile(document, photo, output, host)` makes `{ convert, layers }`: a
  `ConvertRequest` (sink `'Bytes'`, `inspect` and `measure` null) and the
  agent's layers; `photo` gives `source` and `input`, `output` the render's
  fields (`resize`, `resampler`, `pixel`, `encode`, `metadata`, `dither`,
  `decode_reduce`, `region`), `host` yours (`threads`, `limits`).
- `renderPhoto(pixl, compiled, run, { file, taps })` renders it. The engine
  lowers the request to its graph (`graphFromConvert`), the layers go in after
  the whole grade by edits, and each tap measures a picture on the way.

**The agent's layers.** An agent edits only its own: `agent` (the whole
photo) and `agent: <mask>` (a named mask's), the whole photo's first. Each is
one `Adjustment` node **under a UID made from its name, which it keeps**: an
edit names a layer by its UID, so nothing the host adds or moves changes what
the edit is about. Each holds two stages, linear light (`LinearWorking`) then
the look (Display P3, encoded), each with at most one op of a kind in a fixed
order. **Your `grade` is read, never changed;** the agent's layers sit on top
of the user's own edits.

`apply_edits` answers the change as the engine's own `Edit`s in `data.edits`
(`SetParam`, `AddNode`, `RemoveNode`). A host that keeps the photo's graph
open can give a `SetParam` to `applyEdits` as it is; a layer that comes or
goes has to be wired in, which `renderPhoto` does.

## The controls

`catalogue()` lists every control a person moves (`controls.js`), 198 in
nine groups (light, colour, detail, effects, structure, geometry, lens, ai,
retouch): every field of all 37 `GradeOp` variants and the controls outside
the grade. Each is `{ id, group, op, stage, path | tool, kind, unit,
identity, typical, step, description }`, e.g. `tone.highlights`,
`exposure` (the linear Primary's), `hsl_bands.red.hue`.

**The hints are the engine's** (`x-pixl` in `manifest/engine.schema.json`,
from `src/schema/hints.rs`): the unit, the value that changes nothing, the
range people usually use (Playroom's sliders where it has one, else the
op's doc comment) and a step. **Hints never refuse:** a value outside
`typical` is applied and the answer carries a warning. Six ops are written
whole (Lut, Qualifier, AddColor, Fill, Defringe, Masked) with `put_op`.

## The tools

`toolList('photo')` gives what you register for a photo (`'project'` for a
whole project, below): each tool's `name`, `title`,
`description` (at most 600 characters; the whole list is about 3,300
tokens) and `input_schema` (the JSON Schema subset `schema-check.js`
reads, which MCP's `inputSchema` accepts). `run(name, input, ctx)` runs one.

| Family | Tool | What it does |
|---|---|---|
| look | `describe_photo` | size, format, colour, HDR, RAW; the light (brightness, clipping, saturation, a grey-world hint); the named regions the photo holds; the user's notes; what the document holds |
| | `preview` | the document rendered at your preview size; without `consent.full_resolution` a crop is shown no denser than the uncropped photo |
| | `view_crop` | a region at full resolution; **refused unless `ctx.consent.full_resolution`** |
| | `scopes` | histograms, percentiles, clipping and the engine's scopes, as numbers |
| find and mask | `list_finders` | the ways to find and whether you gave each model |
| | `find` | by region, subject, phrase, box, point or face part; the ladder and the cascade; stores the mask by name with its status, area, bounds and an overlay |
| | `combine` | a union, subtraction or intersection of named masks |
| | `refine_mask` | feather, shift, grow, smooth, contrast, invert, the engine's refine; layers using the mask follow it |
| edit | `list_controls` | the catalogue by group or search word |
| | `apply_edits` | a batch, all or none: set or reset a control, put or remove a whole `GradeOp`, a layer's opacity, remove a layer; on the photo or a named mask |
| | `enhance` | pixl-enhance-v1 at level 0, 1 or 2, with that level's conditioning and tiling from the roster |
| | `denoise` | the RGB denoiser (NAFNet SIDD) as a model step; on a RAW, PIXL's learned demosaic for its filter (demosaic and denoise in one), PMRID on the mosaic only without it (said in `warnings`); a RAW already on the learned demosaic is refused (more is `enhance`) |
| | `upscale` | a 4× upscaler by name, as the enhance chain's `Upscale` step (before the look) |
| | `retouch` | heal, clone or remove (MI-GAN) over a circle or a stroke; undo the last step |
| | `geometry` | crop by rectangle or ratio, rotate, straighten (the measured level, 0.5°–3°), upright, your lens profile and its amounts |
| verify | `measure_mask` | a found mask's shape, pieces, holes and depth edge |
| | `compare` | before and after: two previews and the change in the light figures |
| export | `export_proposal` | the export request for your format, quality and size; **nothing is written**: you show it and the user confirms |

`export_proposal`'s `data.request` is what `renderPhoto` takes: once the user
agrees, render it with `file: true` and write the bytes where they chose.

### A whole project

The photo's tools stop at the photo. The project's reach **any graph the
engine renders**: pages, paint, vector shapes, text, comps, timelines, 3D
scenes and sound. `ctx.project` is `{ graph, resources }`, yours to store;
`ctx.files` holds the files the agent may bring in.

| Tool | What it does |
|---|---|
| `describe_project` | outputs, nodes by UID, what is held, the files it may import |
| `read_nodes` | whole nodes, with their ports |
| `describe_kinds` | every node kind, and the engine's own schema of one |
| `edit_project` | the engine's `Edit`s, all or none; open or mismatched ports come back in `warnings`, the way back in `data.undo` |
| `import_file` | PSD, TIFF, GIF, EPS, PDF, AI, SVG, Lottie or glTF, as nodes |
| `compose` | a `Document`, `Comp` or `Timeline`, as nodes |
| `render_output` | a picture, a sound's levels, or any other value |
| `export_output` | a proposal for `renderProject`; nothing is written |

- **An agent opens nothing you did not give it.** An edit that names a file, a
  library or a model the project does not already hold is refused
  (`NoConsent`).
- **Undo is yours.** Apply an answer's `data.undo` with
  `undoInProject(pixl, project, undo)`: it may bring back a node whose file the
  project no longer holds, which `applyToProject` refuses. Never give it edits
  from a model.
- Without `consent.full_resolution`, `render_output` draws an output under a
  `Crop` or `Framing` node no denser than what that node cuts from. Other
  magnifying nodes are not measured.
- It cannot hear a sound: it reads each channel's peak and level.
- Not reached: live brush strokes, hit tests and snapping, auto-layout,
  design tokens and components' overrides, a client's generative model.

**Every answer has one shape:**

```js
{ ok: true, summary, data, document, project /* only when it changed */, changed /* JSON pointers, nodes[<uid>]/… for a layer */,
  preview /* { image, mime } or two */, files /* written into workdir */, next, warnings }
{ ok: false, error: { code, field, message, valid }, next }
```

- **A refusal is the engine's, translated, never softened:** a `PixlError`'s
  code, message and field (`InvalidRequest`, `TooLarge` and `StaleCache` name
  theirs). A bad tool input is refused the same way, by its field (a slash
  path such as `changes/1/value`), with the valid range or set where the
  schema states one.
- The agent path's own codes: `InvalidInput`, `UnknownTool`, `UnknownMask`,
  `MissingModel` (a model you did not give: no tool picks another),
  `MissingProfile` (no lens profile), `NoConsent`, `NotFound`, `OutOfRange`,
  `Unsupported`. docs/agent/refusals.md lists every refusal and which name their field.
- **A context key you left out is a `TypeError`** naming it (your bug, not
  the agent's); any other throw is a bug and is not turned into an answer.

### The context

`ctx` is yours, per call, and **every value in it is yours: a tool picks
none of them**:

| Key | What |
|---|---|
| `pixl` | `require('@xuckless/pixl-engine')` |
| `engine` | `engineAdapter(pixl, …)` for this photo (below) |
| `models` | `{ has(id), entry(id), ref(id, values) }`: whether you gave a model, its roster entry, its ref filled (`values` fill the ref's `$host` keys beside your own: an enhance level's `conditioning` and `tiling`) |
| `photo` | `{ source, input, info }`: the engine's `Source` and `InputFormat`, and `probe`'s `SourceInfo` |
| `document` | the edit document |
| `workdir` | a directory you own |
| `consent` | `{ full_resolution }`: whether full-resolution crops may leave the device |
| `settings.host` | `{ threads, limits, placement }`; `placement` is `'Cpu'` or `{ Gpu: { cpu_kinds } }` on `ctx.gpu`: the engine refuses a kind with no GPU kernel, so name those (`DecodeFile`, `EncodeFile` …) you want on the CPU |
| `settings.preview` | `{ longest, resampler, pixel, encode, metadata, dither }`; `encode` is `Png`, `Jpeg` or `WebP` |
| `settings.crop` | `{ pixel, encode, metadata, dither }` |
| `settings.framing` | `{ orientation, rotate_resampler, outside }`: what a new framing states |
| `settings.retouch` | `{ space, remove_context }` |
| `settings.analyze` | the engine's `Measure`: `at` `'Working'`, `domain` `'Linear'`, the bins, percentiles and clip points; the figures are of linear light |
| `settings.scopes` | the `ScopeSpec` the scopes tool asks for; null, or one naming no scope, gives the numbers without grids |
| `settings.lens` | the `LensCorrection` you have for this photo, or null |
| `settings.raw_noise` | the `MosaicNoise` PMRID is told on a RAW, when the learned demosaic is not given (the learned demosaic is told what its ref states) |
| `settings.export` | `{ formats: { [name]: Encode }, resampler, pixel, metadata, dither }` |
| `scope`, `notes` | the user's stored feedback (optional) |
| `gpu`, `cache` | the GPU session and a render cache (optional) |
| `sessions` | loaded models for a render's model steps (optional) |
| `signal` | an `AbortSignal` (optional) |

## The human path

- **`auto({ engine, phrases, find_timeout_ms, signal })`**
  handles one photo: the named planes it holds (`NAMED_PLANES`, each over
  `PRESENT` of the frame), the subject plane, then the phrases the user
  typed (`[]` for none), each routed and checked. It resolves `{ proposal,
  plan, dropped }`: `proposal` is the masks (`{ scene, flags, unconfirmed }`),
  `plan.targets` what was looked for, and `dropped` what was set aside (a
  tool's name, a repeat, a plane whose model did not run) with its reason,
  which never fails the photo.
- **`select({ engine, target, find_timeout_ms, signal })`** handles one
  target the user named (a word, a click, a box): `{ label, finder, prompt,
  box, points?, intent, subject }`, checked (a malformed one is a
  `TypeError` naming the field), or `route({ label, intent, subject })` for a
  typed word, which brings its partner. A box running off the frame is
  clamped (`box_clamped_from`); one wholly outside fails its rung.
- **The same masks as 0.21's no-brain flow:** `__test__/golden.test.js`
  holds it against results recorded at 0.21.

## The router

**Code decides how a name is found** (`route.js`). The
label is cleaned (lower case, `_` to a space, trimmed), then the first rule
that matches wins:

| The name | Finder kept | Its partner (agreement) | Kind |
|---|---|---|---|
| sky, clouds | the phrase (SAM 3) | the DINOv2 sky plane | stuff |
| trees, grass, plants, foliage, forest, lawn, bush… | the DINOv2 vegetation plane | the phrase | stuff |
| water, lake, sea, river, creek, pond, ocean… | the phrase | the DINOv2 water plane | stuff |
| hair; face; skin, arms, hands; clothes, shirt, jacket, dress, suit… | the phrase | the Selfie plane | thing |
| eyes, lips, mouth, brows | Face Mesh's outlines (`face_part`) | none | thing |
| the photo's subject | the phrase | the U²-Netp subject plane | thing |
| anything else | the phrase | none | thing |

- **Which of the two is kept is measured** (B1: 300 COCO-Stuff val2017
  images), by a rule written first: per class, the finder with the higher
  median IoU against the truth is kept and the other is its partner.

  | Class | Images | DINOv2 plane | SAM 3 phrase | Kept |
  |---|---|---|---|---|
  | sky | 78 | 0.845 | 0.885 | the phrase |
  | vegetation | 105 | 0.669 | 0.378 | the plane |
  | water | 22 (few) | 0.855 | 0.923 | the phrase |
  | the largest object (U²-Netp's subject against the phrase) | 288 | 0.532 | 0.733 | the phrase |

  **SAM 3 finds one instance, not a region.** For "trees" or "grass" its
  best instance is one tree or one patch, which is why vegetation keeps the
  plane. The hair, skin and clothes rows keep the phrase unmeasured
  (COCO-Stuff has no truth for them).
- The phrase finder is SAM 3, else EfficientSAM3: whichever the host gave a
  ref for (`refs['sam3']`, `refs['efficientsam3-ev-m']`), in that order.
  With neither, the phrase attempt fails with `code: 'MissingModel'`, and
  the ladder falls back to the plane (or, in `select()`, to SAM 2.1 on the
  user's box).

## The engine

**`engineAdapter(pixl, options)` wraps `@xuckless/pixl-engine` for one photo.**
- Every option is required (a missing one is a `TypeError` naming it):
  `frame`, `preview`, `run`, `planes`, `refs`, `sessions`, `embeddings`, `prompt`,
  `concept`, `measure`, `overlay`, `upright`, `workdir`.
- `workdir` is a directory you own: planes are written there for the grade
  to read as `{ Png: path }`.
- **A finder whose model you did not give fails its attempt** (the engine
  check), and the ladder goes on. Nothing falls back silently.

**Finders:**
- `segment` planes: subject (U²-Netp); sky, vegetation, water (DINOv2);
  hair, face skin, body skin, clothes (Selfie);
- `text` (SAM 3, else EfficientSAM3, on demand);
- `box` (SAM 2.1);
- `point` (SAM 2.1 on foreground clicks);
- `face_part` (Face Mesh outlines: `left_*` is the subject's left; brows
  beta; blink unmeasured).

Each finder states its kind: `stuff` (sky, vegetation, water) or `thing`.

## The checks and the ladder

**The cascade runs cheapest first, and the first failure ends it:**
1. engine (errors, the attempt's timeout);
2. shape (`measure_mask`: area, components, largest share, holes);
3. the model's confidence (a plane's certainty, SAM's predicted IoU, a
   score);
4. **agreement:** the IoU of the mask with its partner's (the route's second
   finder; found once per target). **A disagreement is recorded but is not
   a failure:** it cannot say which of the two masks is wrong, so the mask
   ends `unconfirmed` and the ladder does not climb;
5. depth boundary alignment (a thing, when a depth model is given).

**A check that cannot run says `not_run` and why;** it never counts as a pass.

**A target's status:**
- `pass`: every check that ran passed, and something independent confirmed
  the mask (agreement);
- `unconfirmed`: no real check failed, but nothing independent confirmed it
  (no partner, the partner found nothing, or the partner disagreed). A host
  may show the mask as a suggestion. **`unconfirmed` is not
  "probably fine":** on B1's set, 37% of bad stuff masks and 65% of bad thing
  masks (IoU < 0.5 against the truth) end here. Show it as a suggestion the
  user must accept, never apply it silently;
- `flag`: no rung passed.

**The bars are per kind** (`BARS.stuff`, `BARS.thing`), measured by B1 on 300
COCO-Stuff val2017 images (977 outputs of DINOv2, U²-Netp and SAM 3). An
output is good when its IoU against the truth is ≥ 0.7. **The principle,
written before the bars were set:**
- **Filters** (they separate good masks from bad): confidence (a plane's
  certainty, SAM 3's score) and agreement, at the 5th percentile of the good
  outputs (agreement: of the two finders' IoU where both are good).
- **Guards** (they catch a broken mask; they don't grade one): area,
  components, largest share, hole share, the depth edge, at the 1st ("at
  least") or 99th ("at most") percentile of the good outputs.

| Bar | stuff | thing |
|---|---|---|
| area (of the frame) | 0.0102–0.9566 | 0.0005–0.7104 |
| components ≤ | 44 | 20 |
| largest share ≥ | 0.394 | 0.520 |
| hole share ≤ | 0.201 | 0.243 |
| depth edge (boundary alignment) ≥ | 0.009 | 0.128 |
| certainty ≥ (planes) | 0.304 | 0.630 |
| score ≥ (SAM 3) | 0.589 | 0.832 |
| agreement ≥ | 0.754 | 0.746 |

SAM 2.1's predicted IoU (0.7) is unmeasured.
**A thing's smallest area is 0.19's guard (0.0005), not B1's (0.0111):** B1
took it from the largest object per image, and on G1's photos it refused the
small things a user types (a car, glasses, a phone, chairs, a flag). The
thing score bar (0.832) has the same bias; rederiving it from every instance
is deferred until after 0.20.0's models.

**What the bars do on B1's set:**

| | not flagged: good / bad | `pass`: good / bad |
|---|---|---|
| stuff | 86.7% / 37.4% | 63.8% / 0.9% |
| thing | 89.5% / 65.4% | 50.6% / 3.8% |

`pass` is limited by the partner, not the bar: of the good thing masks that
missed agreement, 88 of 118 had a partner (mostly U²-Netp) that was itself
wrong.

**The ladder** tries each rung once, in order:
1. the route's finder;
2. a lower threshold;
3. SAM on the target's box (clamped to the frame);
4. the route's fallback (else the finder's stated one). When the fallback
   is the partner, the finder it stands in for becomes the partner;
5. **flag**, shown as "uncertain".

An agent that wants a second look calls `find` again with other words.

## The user's notes

`notesFor(notes, scope)` returns the user's words for this scene and camera
(`{ scene, camera }`), most specific first; `describe_photo` answers them
from `ctx.notes` and `ctx.scope`. You store them.

## Testing

```sh
node --test                                  # the fake engine: every tool, the human path, the manifest
node integration/engine.js <workdir>         # the real binding, built with enhance (by hand)
```
