# pixl-agent's refusals (decision 46, C2's audit)

Every refusal a tool can answer, and whether it names its field and its
range. A tool answers `{ ok: false, error: { code, field, message, valid } }`
(bindings/agent/tools/answer.js); `field` is the engine's (a dotted path into
the `ConvertRequest`, e.g. `grade.layers[2].stages[1].ops[0]`) or the tool
input's (a slash path, e.g. `changes/1/value`).

## The engine's (`PixlError`, src/error.rs)

The edit tools (apply_edits, refine_mask, combine, enhance, denoise, upscale,
retouch, geometry) render nothing: they check what they write against
`engine.schema.json`, so a shape the engine cannot read is refused there, by
the input's field. What the schema cannot say (a range, a field "required
exactly when", a combination) is refused by the engine at the next render:
`preview`, `view_crop`, `scopes`, `compare`. `describe_photo` runs `analyze`;
`measure_mask` and `geometry`'s straighten and upright run the adapter.

| Variant | Can surface from | Names its field | States its range |
|---|---|---|---|
| `InvalidRequest` | every render, analyze, the adapter | yes, `field` (800 call sites in src/ name one) | in the message only (`valid` is null) |
| `TooLarge` | every render, analyze | yes, `field` | yes, in the message (pixels and side against the limits) |
| `StaleCache` | a render of a master-cache source | yes, `field` | n/a |
| `FormatMismatch` | every render, analyze | **fixed:** answered as `input` (the variant is about nothing else) | n/a |
| `EncoderUnavailable` | a render | **fixed:** answered as `encode` | n/a |
| `Encode` | a render | **fixed:** answered as `encode` | n/a |
| `Metadata` | a render | **fixed:** answered as `metadata` | n/a |
| `Unsupported` | every render, analyze, the adapter | no: names an `operation` (in the message) | no |
| `Color` | every render, analyze | no: names an `operation` | no |
| `Model` | a render with a model step, the adapter's finders | no: names a `stage` (tensor or runtime mismatches the caller cannot fix by a field; one it can is an `InvalidRequest`) | no |
| `Grade` | a render | no: names a `stage`. Outside the GPU path every site is an internal buffer check behind a field-naming refusal (grain chroma and defringe on a grey image are refused at validation, grade.rs) | n/a |
| `Invariant` | a render | no: the stage and the first bad sample's grade field lead the message (Pass 98) | n/a |
| `Decode`, `Io` | every render, analyze | no: the source's (not a request field) | n/a |
| `NotImplemented` | a render needing a feature the build lacks (`enhance`) | no: names the `feature` | n/a |
| `Cancelled` | any call under `ctx.signal` | n/a | n/a |

A finder's engine error inside `find` is not a refusal: the ladder records it
on the attempt and climbs; `find` answers `NotFound` or `MissingModel` when no
rung found anything.

## The agent path's own

| Code | Tools | Field | Valid |
|---|---|---|---|
| `InvalidInput` | every tool (its `input_schema`, then each tool's own checks) | the input's slash path; a missing or unknown field names that field | the schema's `enum` or `[minimum, maximum]` where it states one |
| `UnknownTool` | `run` | `name` | every tool's name |
| `UnknownMask` | combine, refine_mask, apply_edits (`on`), measure_mask | the input naming the mask | the document's mask names |
| `MissingModel` | find, enhance, denoise, upscale, retouch (remove) | `model`, or the input that chose it (`by`, `level`) | n/a: no tool picks another model |
| `MissingProfile` | geometry (`lens: "profile"`) | `lens` | n/a |
| `NoConsent` | view_crop | `consent.full_resolution` | n/a |
| `NotFound` | find, geometry (no measured lines) | `by`, `straighten`, `upright` | n/a |
| `OutOfRange` | geometry (straighten outside 0.5°–3°) | `straighten` | `[0.5, 3]` |
| `Unsupported` | denoise (a RAW not in a Scene develop, or one whose learned demosaic already denoises), measure_mask (a combined or outline mask) | `raw`, `mask` | n/a |

**Hints never refuse.** A value outside its `x-pixl` `typical` range is
applied, and the answer carries a warning.

## Gaps left open

1. **The engine's ranges are text.** `InvalidRequest`'s detail states the
   range ("`0.0..=0.5`") in words; the error carries no structured range, so
   `valid` is null for every engine refusal. Closing it means a
   `valid: Option<Range>` on `InvalidRequest` (an engine change across 800
   sites, a migration for hosts).
2. **`Unsupported`, `Color`, `Model` name an operation or a stage, not a
   field.** Many `Unsupported` sites are the capability table refusing a
   combination of fields (`resize` on a source, a `raw decode` mode); naming
   the field there is per-site work in src/request.rs and the decoders.
3. **Two path styles.** The engine's fields are dotted with brackets, the
   tool inputs' are slash paths; an agent sees both. Unifying them is a
   breaking change to `PixlError::InvalidRequest`'s `field` text, not done.
