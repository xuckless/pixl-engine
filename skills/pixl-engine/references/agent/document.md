# The edit document and the controls

Up: [index](index.md). Related: [tools](tools.md), [wiring](wiring.md), [grade](../grade/index.md), [convert](../convert/index.md).
Full docs: bindings/agent/README.md ("The edit document", "The controls"). Example tests: bindings/agent/__test__/tools.test.js, manifest.test.js; bindings/agent/integration/engine.js (`parity`).

What an agent edits is the engine's own JSON: the look-bearing fields of a `ConvertRequest`, verbatim as the engine's serde writes them, the agent's layers as nodes of the engine's graph, and the named masks. `renderPhoto` renders it. Don't invent an intermediate edit format or a slider mapping: store this document, and read slider units and identities from `catalogue()`.

## A document per photo

Use: `newDocument`, `checkDocument`, `EditDocument`, `MaskRecord`, `ENGINE_FIELDS`, `Problem` (bindings/agent/index.d.ts).

`ENGINE_FIELDS` are `raw`, `color`, `lens`, `framing`, `retouch`, `grade`, `enhance`, `upscaler`, `output_sharpen`, `hdr`, `sdr`, `gain_map`, `overlays` (null for the engine's `None`). `version` is 2 and `layers` holds the agent's nodes. `masks` maps a name to `{ mask, kind, file, status, found_by, checks, area, bounds }`. Start a document from the state the user left the photo in (the user's own layers in `grade`, a RAW's `raw` develop, the `framing`):

```js
const { report: info } = await pixl.probe({ source: { Path: photo } })
const doc = agent.newDocument({ color: 'Preserve', grade: userRecipeAsEngineJson, framing: userFraming })
const problems = agent.checkDocument(doc) // [] or [{ path: '/color', message: 'must be one of …' }]
```

Traps:
- `color` is required (the engine has no default `ColorPolicy`): `newDocument` throws `TypeError` without it, or for a key that is not a document field. Which policy: [colour](../colour/index.md).
- Not in a document: `source`, `input`, `sink`, `threads`, `limits`, `region`, `inspect`, `measure`, and the output fields. The photo, the host and the call give those ([compile](#rendering-a-document)).
- A tool never changes the document it was given; it answers a new one. You store the document and its history (undo is a stack of documents): [wiring](wiring.md#sessions-and-undo).
- A raster mask's plane is a PNG in your workdir (`masks[name].file`) that the document points at: keep the file as long as any kept document names it.
- A RAW's document should start as you develop it: a `Scene` develop with PIXL's learned demosaic for `probe`'s `raw_cfa` ([enhance](../ai/enhance.md#the-learned-demosaic)); `denoise` then refuses (more is `enhance`).

## The agent's layers

Use: `EditDocument`, `LayerNode`, `layerEdits` (bindings/agent/index.d.ts).

An agent edits only its own layers: `agent` (the whole photo) and `agent: <mask>` (a named mask's), the whole photo's first. Each is one `Adjustment` node in `document.layers`, under a UID made from its name that it keeps for good. Each holds two stages: linear light (`LinearWorking`), then the look (Display P3, encoded), each with at most one op of a kind in a fixed order. The user's `grade` is under them, read and never changed. Layer anatomy: [grade](../grade/index.md).

`apply_edits` answers what it did as the engine's own `Edit`s in `data.edits` (`SetParam`, `AddNode`, `RemoveNode`); `layerEdits(before, after)` makes the same list from any two states.

Traps:
- A `SetParam` can go straight to `applyEdits` on a graph you keep open. A layer that comes or goes has to be wired in after the grade, which `renderPhoto` does.
- Store the user's recipe as it was, `document.layers`, and any other field the agent changed (`framing`, `retouch`, `enhance`, `lens`, the RAW's `demosaic` and `mosaic_denoise`).
- When the user moves a slider after a session, recompile the recipe and keep the agent's layers on top: an agent edit is relative to what is under it.

## Rendering a document

Use: `compile`, `renderPhoto`, `Run`, `Placement` (bindings/agent/index.d.ts).

`compile(document, photo, output, host)` makes `{ convert, layers }`: a `ConvertRequest` (sink `'Bytes'`, `inspect` and `measure` null) and the agent's nodes. `photo` is `{ source, input }`; `output` every one of `resize`, `resampler`, `pixel`, `encode`, `metadata`, `dither`, `decode_reduce`, `region`; `host` both of `threads` and `limits`. `renderPhoto(pixl, compiled, run, { file, taps })` lowers the request to its graph, puts the layers after the grade, renders, and measures at each tap.

```js
const compiled = agent.compile(doc, { source: { Path: photo }, input: 'Jpeg' },
  { resize: { Scale: { factor: 0.5 } }, resampler: 'Lanczos3', pixel: { depth: 'Eight', channels: null },
    encode: { Jpeg: { quality: 85, subsampling: 'Half', optimize: false, gain_map: null } },
    metadata: { exif: true, icc: true, xmp: true, iptc: true }, dither: 'None',
    decode_reduce: null, region: null },
  { threads: 8, limits: null })
const { image, size } = await agent.renderPhoto(pixl, compiled, { placement: 'Cpu', gpu: null, cache, sessions, signal }, { file: true, taps: [] })
```

Traps:
- A missing `photo`, `output` or `host` key is a `TypeError` naming it (`compile: output.region is required`): pass `null` where the engine allows none.
- `pixl.convert(compiled.convert)` alone leaves the agent's layers out.
- `placement: { Gpu: { cpu_kinds } }` names the node kinds you keep on the CPU: the engine refuses a kind that has no kernel ([gpu](../grade/gpu.md)).
- An export the user confirmed is yours to write; the tools never write it ([export_proposal](tools.md#export)).

## The controls' catalogue

Use: `catalogue`, `control`, `Control` (bindings/agent/index.d.ts).

`catalogue()` lists 209 controls in nine groups (`light`, `colour`, `detail`, `effects`, `structure`, `geometry`, `lens`, `ai`, `retouch`): every field of all 37 `GradeOp` variants and the controls outside the grade. Each is `{ id, group, op, stage, path | tool, kind, unit, identity, typical, step, description, whole_op }`; the hints are the engine's (`x-pixl` in bindings/agent/manifest/engine.schema.json).

```js
agent.control('tone.highlights') // { op: 'Tone', stage: 'look', path: ['highlights'], unit: 'amount', identity: 0, typical: [-1, 1], step: 0.01, … }
agent.control('exposure')        // the linear Primary's, unit 'stops', typical [-5, 5]
```

Traps:
- `typical` is advisory, never a limit: a value outside it is applied with a warning. Never clamp to it in the host.
- A control with `tool` (crop, upright, lens amounts, enhance, denoise, upscale, retouch) is set by that tool, not `apply_edits`. Six ops (`Lut`, `Qualifier`, `AddColor`, `Fill`, `Defringe`, `Masked`) are written whole with `put_op` (`whole_op: true`).
- `identity` is the value that changes nothing (the engine's identities are bit-exact): reset a control to it, not to 0.
