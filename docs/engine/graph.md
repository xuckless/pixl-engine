# The graph (`src/graph/`, S1 + S2)

The one typed graph and its CPU executor
(its types derive serde). This file is the
contract as built. Time is `crate::time` (`Rational`, `Time`, `FrameRate`,
timecode; moved out of `video.rs`, which re-exports it).

## Types

- **`Uid(u128)`**: minted by the caller, serde as 32 hex digits, a field
  names a node `nodes[<hex>]`. `Uid::derive(namespace, path)` = the first 16
  bytes of SHA-256(namespace big-endian ‖ path), for importers.
- **`Graph { nodes, outputs: Vec<Output { name, from }> }`**,
  **`Node { uid, name (report only), kind: Kind, curves, inputs: Vec<Input { port, from }> }`**.
  Every node has exactly one output. Edges are explicit; a variadic port
  takes several edges in order. Node order means nothing to evaluation.
- **`Kind`** (`kind.rs`): a `NodeKind` behind an `Arc`, which it derefs to;
  `From<NodeKind>`, and it serialises, compares and prints as one. Clones of a
  graph share it, so `apply_edits` copies only the nodes it changes. The first
  render of a kind writes it down (its digest and its
  strings, `named.rs`) and keeps that on it; the only way to change it, a mutable deref,
  drops it. So an unchanged node is not written again by a later render, with
  or without a cache.
- **`Value`** (`value.rs`): `Image(Arc<ImageValue>)`, `Plane`, `Geometry`
  (a `Geometry`: the document's `VectorPath`, which it derefs to and is made
  `From`, and its flattened outline), `Transform([f64; 16]` column-major, element
  `(r, c)` at `c*4 + r`), `Scalar`, `Vector`, `Audio`, `Mosaic`,
  `Measurement(Arc<dyn Any>)`, `Scene`, `Encoded`; `ValueType` matches.
  Scalar, Vector and Transform are **parameter types**: evaluated while the
  plan resolves their consumers.
- **`ImageValue { rect, channels: 1|3, rgb: Pixels, alpha: Option<Pixels>, colour: ColourState }`**:
  always linear PixlRGB, 1.0 = SDR white; alpha straight, its own plane.
  `ColourState { headroom_nits: Option<f32> (peak cd/m², 1.0 = 203), referred: Scene|Display }`.
  `Pixels::Cpu(Vec<f32>)`; `Pixels::Gpu(GpuPixels { buffer, offset, len })`
  is an image left on a GPU session's device (see "The GPU executor"),
  refused by `cpu()`.
- **`PlaneValue { rect, data, role: Coverage|Key|Depth|Flow|Weight }`**.
- **`Rect { x: i64, y: i64, width, height }`** on one canvas grid; may be
  negative or empty. `union`, `intersect`, `grow`, `span`, `around` (outward
  from reals), `pixels`; `copy_overlap(src, src_rect, dst, dst_rect, ch)` is
  the one crop/paste; `ImageValue::cut` / `PlaneValue::cut` re-cover a value
  on a rect (transparent / 0 outside, the same `Arc` when equal).

## Parameters (`curve.rs`)

A payload is an ordinary serde struct; constants stand in it. A
`ParamCurve { path, curve }` overrides one leaf by JSON pointer into the
payload (`/exposure`, `/ops/0/Primary/exposure`; a vector leaf per
component, `/offset/1`); each path at most once per node.
`Curve = Constant | Keys(Vec<Key { at, value, interp: Step|Linear|EqualPower|Bezier { out, in_ } }>) | Expr { source, seed, inputs: Vec<(name, Uid)> } | Driven(Uid)`.
Keys are held before the first and after the last; a segment runs by its
left key's `interp`; Bezier is anim.rs's cubic in (seconds, value) solved
for time (`anim::solve_u`, `anim::bez`), `out` an offset from the left key,
`in_` from the right, each `dt` inside the segment. `EqualPower` is a fade of
equal power: rising from `a` to `b`, `a + (b − a)·sin(u·π/2)`; falling,
`b + (a − b)·cos(u·π/2)`, `u` 0..1 along the segment, so one sound out and one
in keep the squares of their gains at 1. `Expr` evaluates
`crate::expr` with its inputs' Scalars and `time`; `seed` keys its
randomness (a stated field: the expression context needs one). A curve's
inputs must output Scalar and are real dependencies (cycle-checked,
evaluated during resolution). Resolution sets each leaf on a copy of the kind
(a float takes the value, an integer rounds, a bool is `round(v) ≠ 0`; a
missing or non-numeric leaf is refused by `nodes[<uid>].curves[i].path`, and a
negative sample on an unsigned field by `…curves[i].curve`). The leaves graphs
animate and edit are set in place (`patch_typed_leaf` lists them; a
`GradeOps` op and a `Composite`'s blend go to JSON and back alone); the others
go through JSON and back, once for a run of them. A node with no curves is
used as written.

**Editing keys** (`curve_edit.rs`): `Curve::edited(&CurveEdit)` answers a new
keyed curve; over C it is the call `edit_curve { curve, edit }`.

- `InsertKey { at }` leaves the curve as it is (a Bezier is split by de
  Casteljau at the `u` solving `x(u) = at`). Refused by `at` on a key, inside
  an `EqualPower` segment, and where a half would need a handle outside itself
  (both handles very long: their times cross far enough).
- `MoveKey { index, at, value }` stays between its neighbours; handles are
  offsets and go with the key, and one longer than its segment is shortened
  along its own direction.
- `RemoveKey { index }`: the joined segment keeps the earlier `interp`; a
  Bezier takes the removed segment's far handle, or a zero one.
- `AutoHandles` makes every segment a Bezier with thirds for handle times and
  monotone Catmull-Rom tangents: an end key takes its line's slope `d`; an inner
  one 0 where `d_(k−1)·d_k ≤ 0`, else
  `(v_(k+1) − v_(k−1))/(t_(k+1) − t_(k−1))` held to `3·min(|d_(k−1)|, |d_k|)`.

**Timecode** (`time.rs`): `timecode(t, rate, drop)` writes `HH:MM:SS:FF`, or
`HH:MM:SS;FF` where it numbers drop-frame (29.97 and 59.94);
`read_timecode(text, rate)` reads either back to the frame's exact time, and
refuses by `text` a label drop-frame skips, or `;` at another rate. Over C:
the calls `timecode { at, rate, drop }` and `read_timecode { text, rate }`.

## Ops: adding a node kind

Write a payload struct (`Debug, Clone, PartialEq, Serialize, Deserialize`,
`deny_unknown_fields`) in its own file under `src/graph/nodes/`, `impl Op`
for it, and add `Variant(path::Payload),` to the `node_kinds!` list in
`src/graph/mod.rs`. That generates the `NodeKind` variant, its name and the
dispatch. `NodeKind::Plugin(PluginNode { id, params })` builds its op from
`Resources::plugins[id]` (`PluginOp::build(&params) -> Arc<dyn Op>`).

```rust
pub trait Op: Send + Sync {
    fn ports(&self) -> Vec<PortSpec>;                       // name, ValueType, Required|Optional|Variadic
    fn output(&self) -> ValueType;
    fn validate(&self) -> Result<(), PixlError> { Ok(()) }  // fields relative to the payload
    fn times(&self, at: Time, port: usize, span: RenderSpan) -> Option<Vec<Time>> { None } // `at` alone
    fn time_varying(&self) -> bool { false }                // reads `at` itself
    fn extent(&self, cx: &PlanCx) -> Result<Option<Rect>, PixlError>;
    fn reach(&self, out: Rect, port: usize, cx: &PlanCx) -> Reach;   // Rect(r) | Whole
    fn reaches(&self, out: Rect, ports: &[usize], cx: &PlanCx, into: &mut Vec<Reach>) { /* reach of each */ }
    fn identity(&self, cx: &PlanCx) -> Option<usize> { None }
    fn exact(&self) -> bool { true }
    fn eval(&self, cx: &mut EvalCx, inputs: &Inputs) -> Result<Value, PixlError>;
}
```

- Ports are indexed in `ports()` order. Every method sees the payload
  resolved at the instance's time. An op's `InvalidRequest` names a payload
  field (`opacity`, `ops[2].exposure`); the executor prefixes
  `nodes[<uid>].`.
- `PlanCx { at, scale, span, inputs: &[PlanIn { port, extent, value }], extent, resources, limits }`
  (one entry per edge, in edge order; helpers `input_extent`, `inputs_union`,
  `value`, `transform`). Parameter inputs carry their value at plan time,
  so extents, reach and identities may read them; `identity` is asked
  before extents are known.
- `EvalCx { uid, field: "nodes[<uid>]", rect, threads, cancel, limits, plan: PlanCx, checks (crate), detail }`:
  make exactly `rect` (a raster output); inputs cover at least what
  `reach` asked, clamped to their extents, possibly more. At eval every
  `PlanIn` carries its value. `detail` is one line for the report.
- `Inputs { items: Vec<(port, &Value)> }`: `one`, `many`, `image`, `plane`,
  `scalar`, `transform`.
- `reach` is not asked for non-raster ports, nor by a node with no extent
  (its raster inputs are made whole). Use `crate::par` for threads; output
  must not depend on the count.
- Shared helpers: `nodes::still::linear_image(&Image, field, threads)` (a
  tagged SDR picture → linear PixlRGB `ImageValue`, alpha split; untagged
  refused); `nodes::grade_ops::hdr_scale(&ColourState)`;
  `nodes::transform3::{IDENTITY, mul, inv3, inv_affine}`; the sampler is
  `crate::warp::warp` (per-pixel inverse map, taps widened where it
  minifies), used by `Place` with a one-pixel transparent border so the
  warp's edge clamp reads alpha 0. Where `Place`'s map keeps its axes (a
  scale, a flip, a shift or a quarter turn, with no perspective) the taps and
  weights are made once a column and once a row, and a source row summed under
  the columns' taps is kept while it is read: the same sums in the same order,
  so the same bits.

## Builders

`ConvertRequest`, `Document`/`DocumentLayer`, `Comp`/`CompLayer` and
`Timeline` are kept only as the input types of `graph_from_convert_request`,
`graph_from_document`, `graph_from_comp` and `graph_from_timeline` (and of
the importers that go through them): plain data that holds no behaviour.
They have no evaluators of their own; every field the
lowering does not read is gone or refused by name. Whether the four types
stay is decided: they do (TODO.md D10, 2026-12-23). A caller may also write
the graph directly.

## Render (`render.rs`)

`render(RenderRequest { graph, outputs: Vec<String>, at, span, roi, scale, placement: Placement::Cpu, threads, limits, cancel, cache, resources }) -> RenderReport { outputs: Vec<(String, Value)>, nodes: Vec<NodeReport>, checks, transfers }`.
`Resources` holds what a payload names by key: `stills`, `plugins`,
`frame_sources`, `audio_sources`, `files`, `model_sessions`, `fonts`,
`gpu_frames`, `meshes`, `pixels`.
Synchronous, pure in its inputs, keeps nothing. `roi` applies to every
raster output (`None`: each one's extent). `NodeReport { uid, kind, at, micros, rect, cache_hit, exact, detail, device, parity }`;
`RenderReport::transfers` lists every move between the CPU and a device.
`RenderReport::region` is given exactly when `roi` is: `RegionReport {
inexact }` names, in evaluation order and each once, the nodes the outputs
stand on that measure what they see (`Op::exact`), one served from the cache
included and one under a pinned value or hidden under an opaque picture left
out. Empty: the region is the full render, cut. Nodes a driver reads are not
in it: a driver is made over its whole picture.
`placement` is `Cpu`, `Gpu(GpuTarget)` or `PerNode { gpu, cpu_nodes }`
(see "The GPU executor").

## Planning order (`plan.rs`)

1. **Check** the graph once: uids unique; every edge names an existing node
   and a port of the op, with matching type, at most one edge on a
   non-variadic port; required ports connected; curves valid and driven by
   Scalar outputs; output names unique; no cycle over edges and curve
   inputs (refused by `nodes`, naming the cycle's uids).
2. **Expand** instances `(uid, time)` backwards from the outputs. Each
   instance is resolved at its time (curves sampled, drivers evaluated),
   validated, its edges expanded through `Op::times`; parameter-typed
   inputs are evaluated right then by their own (memoised) render.
3. **Identities**: a resolved node whose `identity()` names a port with
   exactly one edge becomes a wire to that edge's instance.
4. **Order** the instances the outputs reach through raster edges, each just
   before what first reads it, the input with most values waiting first. An
   instance is numbered as it is built and one map finds it by `(uid, time)`;
   from the order on, a node is its place in it and nothing is searched by uid.
5. **Extents** forward; **rectangles** backward: each output's
   `roi ∩ extent`, each input the union of its consumers' `reach`,
   clamped to its extent (`Whole` asks the extent).
6. **Limits** on every planned rectangle (`TooLarge`, field `nodes[<uid>]`)
   before any buffer.
7. **Evaluate** forward; `cancel` checked before each node (and counted as
   steps); each value dropped after its last consumer. After each node:
   the value covers its planned rect exactly, every sample is finite,
   alpha and coverage lie in `0..=1` (`sanity::Checks`, `Invariant` naming
   `nodes[<uid>]`).

**Folded layers on the CPU** (`plan/folded.rs`). A `Composite` or a `Shapes`
lays on its chain's one canvas: the picture under is taken from its maker where
this node is its last reader and nothing of it is cut away, and copied where the
cache, an output or a pin holds it too. A picture cut or padded for it is the
canvas, not copied again. A `Composite`'s `over` that is a
`VectorFill`, a `VectorStroke` (gradient or solid paint; text is a fill of
`GlyphOutlines`) or a `RampFill` that nothing else reads is not made: it is laid
from its payload, and its mask with it where that is paths' coverage (an
`AlphaToPlane` of a fill or stroke, such planes `Intersect`ed). Any other `over`
(a placed picture, a filter's or a group's result) and any other mask are read
as they are. Every blend mode, space and opacity folds, a mode a tile at a time.
A run of layers made from payloads alone (`Shapes` included), each the next's
`under` and no value the cache keeps, is one evaluation, by `Shapes`' rows of
tiles. A layer that is not one colour by its coverage alone goes a span of a
row at a time: its weights (clips, mask, opacity), its paint only from the
first pixel they let through to the last, then the source-over over slices,
eight pixels at a time, a whole opaque eight a copy. Sample for sample what the nodes make one at a time, at any thread count.
A node that would save neither a picture nor a copy is evaluated by itself.
A `RampFill` made by itself walks its stops from the last point's and computes
one colour for a run of points as far along, the same bits as each alone.
A node not made has its report (`drawn with its reader`) and is not kept in the
cache: a later render lays it again. Not folded: a pattern paint or a group of
paths as a payload (their pictures are made and read), `LinearGradientFill` and
`RadialGradientFill` (the same), `Boxes`, `Sprites`, `LayerMix`.

Each sample is looked at as it is written, in the walk that writes it; the rest
of the canvas is a copy of a picture its own node checked, or clear (a pinned
picture, which no node made, is looked at first, on what is taken of it). A bad
sample names the first node of the chain that wrote one, or the path or ramp
whose own sample is bad.

**A picture read by rows.** A `Still` of 8-bit grey or RGB (SDR) whose way in is
a table a channel and a matrix (not Little CMS, not a log curve), read by one
`Place` alone, both on the CPU, is not made, where that place keeps its axes
(scales, flips, shifts, quarter turns) under `Bilinear`, `CatmullRom` or
`Lanczos3`. The place converts the codes into one small row buffer a thread as
it sums them (`Place::read_rows`, `warp::warp_axes`), looking at each row's
samples there: a bad one is refused by the `Still`'s uid. Its report says `read
by its reader, a row at a time`. It is not kept in the cache, whatever room
there is: the codes are the caller's already and the picture is 16 bytes a
pixel, so every render that draws the place anew converts the rows it reads. A
picture the cache already holds is read as it is. Made as ever: an output, a
pinned node, a picture two nodes read, one brought to a proxy's scale, and any
under a turned map, a camera's or `Nearest`. Sample for sample what the two
nodes make one at a time, at any thread count.

`warp_axes` takes every picture this way, made or not: a row at a time inside
its one-pixel clear border, premultiplied, with no bordered copy. An opaque
picture's rows are a copy of its colour and its alpha sums are made once a
column. Eight columns are summed side by side where they have as many taps.

## Cache (`cache.rs`)

`RenderCache::new(budget_bytes)` (caller-owned `Arc`, LRU, a value bigger
than the budget is not kept; a picture or mesh shared by several values counts
in each). `NodeKey` = SHA-256 over kind name, the
payload's digest (SHA-256 of what it serialises, fed as it stands with no text
between, `named.rs`: each value's tag and bits, lengths, field and variant names
in order, so `-0.0` is not `0.0`; for a node with curves, of that
digest and each curve's path and sampled value's bits, so nothing is written
per frame), the identity of every resource it names (the `Arc`,
not its bytes: new content under a key is a new `Arc` and a miss; a
`FrameProvider` or plug-in must answer the same for the same request; each
string once, in sorted order), then the
length and modification time of every file path it states, the inputs'
`(port, key)`, rect, scale, whether it
was made on its ink alone, and the
time only when the node (a non-`Constant` curve, `time_varying`) or
anything upstream varies. A resource key is hashed, not what it holds: a
changed still, file or picture needs a new key. A GPU frame is the
exception, known by itself, so one key may name each video frame in turn.
A value made on a GPU is kept only once the whole render's checks and
counts have passed, and says whether it was itself checked ("Checks.", below):
one that was not is checked by the first render that reads it from the cache,
and marked checked once that render passes. A node may keep values of its own in the same budget and
eviction: a simulation its states, `Retouch` the picture after its first steps
([geometry.md](geometry.md#retouch-srcretouch)), a `GradeOps` on a device its
picture before the op that changed.

The cache also holds what the last render's plan found (`plan.rs`, `Trail`), beside its
budget: some hundred bytes a node, and no payload. The next render takes a node's
facts and keys from it where the node is the same object (`Kind::is`; the one way to
change a kind makes another), its edges read what they read, and the outputs, time, span
and scale are the last ones'. Every node has to be where it was, or nothing is taken and
the plan is made anew: a layer that became a wire, another branch chosen, an edge moved.
A node that reads parameters is taken with their values where each one's maker was taken
too, names nothing outside its payload, the cache still holds the value, and no node is
pinned (`Run::takes`).
Neither a sample, a key nor the report can tell the two apart
(`a_plan_taken_up_is_the_plan_made_anew`, which makes each kind of change). So a host keeps
the graph it has and edits it: one built afresh each frame is planned afresh. `clear`
drops it too.

The trail also keeps that plan in its order (`Shape`): the places, and each node's
extent, mark, rectangle and what it asked of its inputs. It stands, and no order is
walked again, where the last plan was taken up as above and the region, the limits and
which edges are parameters are the same; anything else and the whole plan is made anew.
While it stands, a node's extent, mark and needs are copied where the node is the same
(its facts, what it names outside itself, its pin) and everything they are worked out
from (its inputs' extents and marks, its own rectangle) equals the kept one; only the
others are worked out again, so an edit costs what it flows to and stops where a fact
comes out equal (`a_kept_plan_is_the_plan_made_anew`, random graphs and edits). Keys,
the cache's look-ups and what is made whole are still decided each render; a node
whose facts, inputs' keys, rectangle and names are the last render's has the key it
had, unhashed. A node rebuilt each render (one with a parameter on an edge) is hashed
each render.

What a render pays a node beside that: the cache is locked once a pass for every
node's names, pins and outputs; a string several payloads state is looked up in the
caller's resources once a pass; and a read only stamps its entry, the order of use
being put right when something is evicted, to the order it would have had
(`eviction_follows_the_order_of_use`).

A source that reads its whole picture whatever part is asked (`Op::brings` =
`Brings::Whole`: `PixelSource`, `Still`, `MemoryFrameRead`,
`FrameSourceRead`, `DecodeFile`, `JpegReconstruct`, `RawEmbeddedPreview`,
`MasterCacheSource`, `RasterImage`) makes it whole in a render with a cache,
so its key does not change with the rectangle: it is read once, and uploaded
once. Each reader is handed the rectangle it asked, copied out on the CPU or
cut by a kernel on the device (a grade there measures, and a resize walks,
all it is handed), so no sample differs from a render without the cache. Its
`NodeReport::rect` is the whole. It is made as asked, as without a cache,
when the whole at 16 bytes a pixel (32 on a GPU placement: the value and its
upload) is past the budget or past `limits`, when it is pinned, when it is a
device output, and when it is made on a GPU and read by the host (an output,
or a CPU node). `RawDevelop` develops only the part asked and `GpuFrameRead`
takes its frame whole or not at all (`Brings::Part`): both are keyed by the
rectangle. Every other node is too, and is not served by cutting a value kept
for a larger rectangle.

At a proxy scale, such a source's picture at its own size is kept too, where
the whole is admitted on the same terms (the budget, the device's binding,
`limits`, no pin), under the very key a full-size render gives it made whole.
Every scale and the full size share it: the source is read once, and at
another scale only the resize runs, to the same bits. It is checked as any
kept value is, its report's `detail` says what it said when made (`from the
picture kept at its own size` where it said nothing), and `cache_hit` still
speaks of the node's own output (the resized picture) alone.

At a scale that makes the source **larger** than it is, the larger picture is
not kept, neither whole nor as the node's output: only the part asked is
resized from the one at its own size, to the whole resize's bits. Kept, each
zoom's copies (16 bytes a pixel, more than the source) push the pictures at
their own size out of the budget, and every zoom converts them again.

**Where that resize runs.** A source read on the device is resized there. So is
one read on the CPU (a file in an ICC profile) whose every reader takes it on
the device, where the device binds it at its own size: it is uploaded once,
kept with its upload, and another scale resizes what lies there. The choice is
the graph's and the device's, never the cache's, so a render with a cache and
one without make the same bits; the node's `parity` is then the resize's.

**The picture under a change.** A node's *still key* is its key but for its
rectangle and its inputs' (their still keys): what it is, wherever it is asked
for, so a pan or a dab leaves it. A picture that lies under a `Composite` (on
`under`), is asked for over less than its extent, and whose still key the
cache's last render asked for while it did not ask for that composite's, is the
picture under the first layer that changed. It is made once over its extent,
under a key of its still inputs and that extent, and its readers are handed
their parts of it, by the same cut as a source's; while the cache holds it, it
is read whatever was asked before. A region is the full render, cut, so no
sample differs. It is admitted on the terms above (the budget, the device's
binding, `limits`, no pin, not a device output, not made on a GPU and read by
the host), and is otherwise made as asked. Painting on the top of a stack
therefore draws the layers under the brush from one kept picture. What was
asked for is remembered from the last render that had layers or placed
pictures.

**What a grade measures is measured once** (`plan/measured.rs`). Dehaze's
atmospheric light and Denoise's noise are the whole input's, whatever part is
asked. With a cache, a `GradeOps`, an `Adjustment` and a `GradeProbe` keep each
under the input's still key, the spaces and ops before the measuring one, and
what of that op the measurement depends on (a Dehaze's radius; a Denoise's
reach and which planes it denoises, so a drag of either's strength keeps it),
with the frame, the scale and the device. The plan looks for them before it asks
for the input: where all are there, the node reads the part grown by its ops'
windows (`grade_reach_held`) and its run applies them, carried from the plan
whatever the cache drops meanwhile (the line says "kept from an earlier render"
for a Dehaze). Where any is missing it reads the whole input, runs the whole
grade and keeps what it measured. A grade with a mask's whole-frame refine, a
pinned node or no cache reads the whole as ever. The kept value is the whole
picture's, so a part is the full render, cut, kept or not.
**What is worked out between frames and from files.** The cache also holds, under
its budget and never changing a sample:

- each block search between two frames (`OpticalFlow`, `FlowFrames`,
  `Stabilise`, `MaskStabilise`, `MaskTransport`), under the two frames' node
  keys, the frame's size, `block`, `search`, the luma matched (the channels'
  mean, or PixlRGB's for the mask holds) and the device that searched. A CPU
  search and a device's are kept apart: their sums need not round alike. On a
  device the shifts stay there. A node that found any says so ("the cache kept
  1 of 1 searches");
- a pattern's tile and a bitmap tip's and its grain's pictures, decoded, under
  the digest of the file's bytes, their format and how they are read (a tip's
  `ink`). The bytes are still read each time; `limits` are held on a kept
  picture as on a fresh one. A live stroke keeps none.

`pin(uid, value)` / `unpin(uid)`: a pinned value
stands for the node's output in every render (held measurements); a re-pin
changes its key, so everything downstream recomputes.

## Edits (`edit.rs`)

`apply_edits(&Graph, &[Edit]) -> (Graph, inverse)`, pure; the inverse
restores the graph exactly. `edit_graph(&mut Graph, &[Edit]) -> inverse` is the
same on the caller's own graph, which a refused list leaves as it was: a host
that keeps one `Arc<Graph>`, edits it through `Arc::make_mut` and hands each
render a clone of the `Arc` copies no node but the edited. `SetParam`, `SetCurve`, `AddNode`,
`RemoveNode` (drops its edges and outputs; refused while a curve is driven
by it), `TakeNode` (the node alone, the inverse of `AddNode`), `Connect` (a port's edges become exactly one or none), `Rename`,
`MoveNode`, `SetOutput`, plus `ReplaceNode` and `SetOutputs`, which are the
exact inverses of list edits. An unknown field, or a `curve` or `from` left
out rather than `null`, is refused when an edit is read. The graph is not
validated here; `render` does that.

## First kinds (`nodes/`)

`Constant`, `Math` (expr over named Scalar ports), `Solid`, `Still`,
`GradeOps { space, ops }` (one-layer one-stage grade through `grade_run`;
reach from `grade_reach_held`; identity only when `ops` is empty, since no
grade op states its identity yet; `exact` false when an op measures),
`Composite { blend: Blend, opacity }` (under/over/mask, the 27 modes via
`grade_run::blended`, identity at opacity 0; `Dissolve` chooses per pixel),
`LayerMix { blend, opacity }` (under/over/mask: a layer's or masked group's
result over its input as `grade_run::composite` mixes it, colour only, the
under's alpha kept), `Transform3`,
`Place { resampler }` with an optional `camera` port taking the one camera
value (`Camera` node, [scene.md](scene.md); no camera: the canvas frame's
`(x, y)` is the pixel) (a plane under a 4×4 is a homography; a wire when
that homography is the identity), `Retime { offset, speed }` (temporal reach).

`PixelSource { key, colour, range, alpha }` reads a caller's decoded
samples, `Resources::pixels[key]` (`CallerPixels`: `u8`, `u16`, `f16` or
`f32`, 1–4 channels): the door for OS decoders and video frames. They carry
no description, so the payload states it — `PixelColour::Space { space }`
(primaries and transfer; SDR or PQ), `Hlg { display_peak_nits }` or
`WorkingLinear { peak_nits }` (linear PixlRGB taken as it stands, its
headroom stated); `SignalRange::{Full, Limited}` (integers only, refused
by `range` for floats); `PixelAlpha::{None, Straight, Premultiplied}`
(`None` exactly for one or three channels, refused by `alpha`). A limited
range or premultiplied alpha is undone in `f32`; otherwise integers go in at
their own depth. `PixelSource`, `Still` and `FrameSourceRead` share the
decoders' one ingest (`pipeline::ingest`; the last two as
`SourceColour::Embedded`, so a PQ still keeps its headroom and an HLG one
is refused).

`MemoryFrameRead { key, frame }` reads a decoder's own buffer,
`Resources::files[key]`: `MemoryFrame` states its size, its `FrameLayout`
(RGB interleaved in any order, planar or `r210`, grey, or YUV planar,
two-plane or packed, with the matrix, range and siting), each plane's offset
and stride, whether its lines are two fields (`FrameFields`: woven, or one
field's kept and the other's interpolated), and its colour, a camera's log
among them.
`EncodeFrame { layout, signal, dither }` makes one for an encoder,
→ Encoded, its planes where `FrameLayout::packed` says; one rounding. The
arithmetic is stated in `src/frame.rs`. On the CPU an interleaved 8-bit RGB
layout with no dither, of a colour picture in an `Sdr` signal of a space PIXL
names with `GamutMap::Clip`, is written in one pass (`frame::write_codes`): the
matrix eight pixels at a time, each code from the inputs at which the curve and
the rounding step up (`cms::Steps`), a pixel like the one before it copied (a
run of them one fill, a row that is the one above it a copy of its bytes), the
same bytes as the move into floats followed by the write. A premultiplied pixel
that is not opaque takes the curve itself. A `FrameProvider` answers
`Frame::Picture` or `Frame::Memory`. `EncodeFrame` and `FrameSourceRead` run
where their placement says; `MemoryFrameRead` is made on the CPU. For hosts: [bring-your-own-codec.md](../guide/bring-your-own-codec.md).

## Planes, masks, Subgraph and document content (nodes)

Masks are `Value::Plane(Coverage)` made by one generator node per `MaskShape`,
shaped by one node per edge control, combined by `PlaneCombine`.
`lower::masks::mask_to_nodes(mask, namespace, source, out)` turns a `Mask` into
these nodes (component order shape, smooth, feather, refine, contrast, shift,
invert, opacity, mode; whole-mask edge grow, smooth, feather, refine, contrast,
shift, invert). Generators wrap `mask_run::plan` + `evaluate` on a one-component
mask, shapers call the `mask_raster` primitives, refine calls `refine_plane`:
the same maths, called, not copied. A generator takes a `frame` Image port whose
extent is the mask frame (geometry-only shapes ask nothing of it).

| Node kind | Ports | Payload | Reach / exact | Replaces |
|---|---|---|---|---|
| MaskRect, MaskEllipse, MaskPolygon | frame | geometry | none / exact | `MaskShape` Rect/Ellipse/Polygon |
| MaskLinearGradient, MaskBidirectionalGradient, MaskRadialGradient | frame | gradient | none / exact | gradient shapes |
| MaskStrokes, MaskRaster | frame | strokes / raster | none / exact | brush and raster shapes |
| MaskRange, MaskWand, MaskEdges | frame (read) | key, space | 0 / whole frame (wand) / edge reach | pixel-keyed shapes |
| MaskDepthRange | frame | the `DepthRange` (its map) | none / exact | `DepthRange` (keyed on the map's own pixels, then resampled) |
| MaskFromPlane | plane | invert | 0 / exact | any plane as coverage |
| PlaneCombine | base?, layer | mode (Add, Subtract, Intersect) | 0 / exact | `MaskMode::combine` |
| PlaneInvert, PlaneOpacity | plane | opacity | 0 / exact | invert, opacity |
| PlaneGrow, PlaneSmooth, PlaneFeather, PlaneContrast, PlaneShift | plane | one number | stated px / exact | edge controls |
| PlaneCurve | plane | `values`, evenly spaced over 0..=1 | 0 / exact | coverage through a curve, straight between its values |
| PlaneRefine | plane, image | refine, space | whole frame, cut / exact | guided, edge snap, bilateral solver, matting |
| PlaneBlur, PlaneOffset, PlaneStrokeBand, PlaneBevel | plane(s) | sigma (0..=1000) / offset / width / size | 3 sigma / shift / whole / 1 | layer-style maths of `apply_styles` |
| Subgraph, SubgraphInput | derived from inner inputs | `graph`, `output` / `name`, `value_type` | delegates to the inner plan (`plan::plan_only`) | nested comps and isolated groups |

Refines compute the whole frame and cut, so they
are exact (the brief allowed inexact); a Subgraph binds each outer input through
a held plug-in seam and refuses an inner time shift on an input, and a
parameter the plan must evaluate from a non-parameter input (CPU placements). Its
render takes the outer cancel token; extent and reach planning carry none.
Subgraphs nest at most 32 deep (`MAX_SUBGRAPH_DEPTH`). A pinned Subgraph is not
inlined on a device.

Document content (`nodes/document/`) takes a `canvas` payload because Geometry
is not a plan-time value, so extents cannot come from a path:
LinearGradientFill, RadialGradientFill, RampFill (a ramp in a space of its own:
an ellipse, a focal circle, an alpha per stop, hard stops, `Pad`, `Reflect` or
`Repeat` past its ends), PaintFill (plane to image),
VectorFill, VectorStroke, PathLiteral, PathLiveShape, PathSimplify,
PathRoundedCorners, PathOutlineStroke, PathBoolean, PathOffset, PathArrowhead
(`vector_ops`, called), PathGroup (several paths as one, its points moved by a
Transform, so a shape is drawn sharp at any pose), (text is its own family, below: `TextShape`, `TextLayout`,
`TextMetrics`, `GlyphOutlines`),
PaintStrokes, EraseStrokes, PatternPaint, Smudge and Mixer (serial along the
stroke: `Reach::Whole`), RasterImage, TileImage (a picture repeated
along two steps over the canvas; with a whole-pixel origin and steps one copy
is made and moved),
Liquify and WarpGrid (the shared
`place::warp_image` sampler, `crate::warp`; their grid and dabs span the
input's extent, or within it the box of a path on the optional `box` port: its
knots and handles, one pixel out), SeamCarve (whole picture,
`exact() = false`), Adjustment (a grade over the backdrop; differs slightly
over a translucent backdrop; its own `Dissolve` takes or keeps each pixel).

A document layer's warp and liquify span its content's box: a picture's own
extent, a vector layer's path grown by its widest stroke (the layer is cut to
it), a text layer's glyph outlines, one pixel out (`GlyphOutlines` feeds the
`box` port, the text being shaped only at evaluation), else the canvas. A
styled layer's box is grown by its styles' reach (text's stays its letters).

**Proxy `scale`: at a proxy scale every picture is made at that scale.**

- A node that brings a picture in (`Still`, `PixelSource`, `MemoryFrameRead`,
  `FrameSourceRead`, `GpuFrameRead`, `DecodeFile`, `JpegReconstruct`,
  `RawEmbeddedPreview`, `MasterCacheSource`, `RasterImage`, and `RawDevelop`, a
  mosaic's first picture: photosites are not resized) is evaluated at its own
  size, and the plan resamples what it made to that size scaled (`Rect::scaled`:
  edges rounded, a side keeping a pixel) with the `Bilinear` kernel, widened by
  the scale, on the CPU or the device (`Op::brings`). At 1/1 nothing is
  touched. A mosaic itself keeps its photosites.
- Pixel lengths a payload states are rescaled once, when the node is planned
  (`Op::at_scale`): `Glow.radius`, `LightRays.length`, `FractalNoise.scale`,
  `Displacement.scale`, `Resample`'s size, `Sequence`'s canvas and wipe
  softness, `PlateProof.canvas`, the block and search sizes of `OpticalFlow`,
  `FlowFrames`, `Stabilise`, `MaskStabilise`, `MaskTransport` and
  `PlanarTrack`, the corners of `CornerPin` and `PlanarTrack`, and
  `AlignTranslation.max_shift`. A measurement reads in the pixels of the
  pictures measured; `Stabilise`'s Transform is in canvas pixels.
- A scene's camera takes its frame scaled, and a `SceneImagePlane` stands as
  large in the world as its picture does at 1/1.

The formula-painted nodes
(gradient fills, `VectorFill`, `VectorStroke`, `PaintFill`) state the canvas
scaled and sample at the canvas point a device pixel stands for
(`document::Proxy`); `PlaneBlur.sigma`, `PlaneOffset.offset`,
`PlaneStrokeBand.width` and `PlaneBevel.size` multiply by it; a `Solid`'s and a
`Crop`'s rectangle scale edge by edge, each rounded (a side with pixels keeps
one); `Place` scales its transform's and camera's canvas pixels on both sides
of the map. The nodes that rasterise on the canvas grid (the stroke family,
`TileImage`, `Liquify`, `WarpGrid`, `SeamCarve`) refuse any scale but 1/1 by
`scale`. Each replaces the same-named `DocumentLayerKind` arm of
`document.rs`.

**Coverage of a path is the area covered** (`vector_tiles.rs`,
`document::fill_coverage`), of the output pixel's square at the render's scale,
on both devices.

- A fill: the winding averaged over the square, from the segments that cross its
  rows (each open subpath closed), then non-zero `min(|a|, 1)` or even-odd `a`
  folded into 0..=1, each component folded by its op as coverages. This is the
  area where the outline does not overlap itself inside the pixel. Where it does,
  windings average before the rule reads them: two turns in opposite directions
  cancel, a doubled turn under even-odd reads as a hole in proportion.
- A stroke: along a segment the box of the band across the pixel,
  `clamp(hw − d + ½) − clamp(−hw − d + ½)` with `hw` the half width and `d` the
  distance, in pixels, so a band half a pixel wide covers half wherever it lies.
  A pixel takes the most any segment, cap, join or run covers, so two parts of a
  stroke sharing a pixel are not added. A band beside its loop (`Inside`,
  `Outside`) is the same box read from the edge. A butt end is a straight edge
  across the pixel. A stroke a pixel wide or more has the value
  `clamp(½ − signed distance)` where one edge is in reach. Where the two axes'
  scales differ, a stroke's pixel side is their geometric mean.
- A coverage within `1/65536` of 0 or 1 is 0 or 1 (`LEAST_COVER`), so that both
  devices paint the same pixels. The device sums a winding in units of `2⁻²⁰` in
  an `i32`, which holds 2047 turns; the CPU in `2⁻³²` in an `i64`.
- `PathBoolean` and `PathOffset` read a distance field (`document::field_of`),
  not coverage. A boolean samples it from the segments near each row of its
  grid (`loops_near`), which gives the field of all of them.

**Vector paths by tile** (`vector_tiles.rs`). `VectorFill` and `VectorStroke`
do not walk every segment at every pixel. One CPU function files the segments
by tiles, for both devices: a pixel reads its tile's list.

- A tile is a square of the canvas: its side the power of two canvas pixels
  (`2^k`, `k` may be negative) nearest to 16 output pixels, so within about
  11.3 to 22.6 of them, on whole multiples of that side. A zoom inside one
  octave keeps the side. Coverage is worked out from canvas points, so which
  tiles are used changes no sample; a pixel finds its own by
  `floor(point / side)`, held to the region filed.
- The region filed is the path's box (its outline's bounds grown by its ink,
  and by a tile) where that holds the pixels asked and is at most 4096 tiles,
  so a pan files nothing; else the rectangle asked grown out to whole blocks
  of 32 tiles, cut to the box where the box holds it.

- A straight segment (its handles on its ends) stays one edge; a curve is cut
  into chords of about two pixels, 64 at most.
- A path is flattened once: a `Geometry` value keeps its outline (and each
  subpath's box) from the first reader on, and fills, strokes, `path_ink`,
  `PathBoolean`, `PathOffset`, `PathPoint`, `PathAlong` and text on a path read it. It is
  immutable, so never stale. The cache charges the outline when the value is
  put in, made or not: its chord count is told from the knots alone.
- An outline is in canvas pixels, so a zoom does not make it again: the key of a
  `Geometry`, `Glyphs` or parameter value made of such values alone names no
  scale, and every scale finds it. One read off a picture, a plugin's and a
  subgraph's do name it.
- What a composite draws from words alone (a fill, a stroke, a ramp) is made
  before the first picture: the outlines are flattened, and then the words of
  the paths the cache does not hold are filed, side by side on the caller's
  threads (64 knots or more a run, each run taking the next path). With a
  cache the words are kept under the node's key at no scale or rectangle and
  the region's tiles, so a zoom inside an octave and a pan over the region
  file and upload nothing new; the header, with the canvas scale, is made each
  render. Each node
  takes its words, or its refusal, in its own turn, so the words, their order
  and the error are those of one thread. A run of several threads files each
  path on one.
- The lists are counted and then filled into one buffer, sized for the group
  and segment tables after them, and a worker keeps its buffers from path to
  path (`vector_tiles::Scratch`): the tiles' and, once the words are made, the
  segments', ops' and groups'.
- A row of tiles gets each column's segments from those lists, or, for a path
  of few segments on few tiles (their product at most 1024: a letter), by
  walking the row's segments once a column. One function walks the row either
  way, and the words are the same. A row's words are counted against the budget
  once it is listed.
- A value's name for the caches takes a knot as the bits of its six
  coordinates in one run, every other field by name.
- On the processor, `VectorFill`, `VectorStroke`, `Shapes` and the chains of
  layers read coverage a run of a row at a time (`Fill::run`, `Stroke::run`):
  a fill's tile with no edge and no step, and a stroke's tile that lists
  nothing, cover all their pixels alike and are worked out once a run. In any
  other tile a fill works out each segment's crossing of the row once
  (`document::Crossing`), adds it whole to the pixels left of it and walks only
  the pixels it crosses; a stroke leaves out a segment whose box is further
  from the pixel than the widest width and a pixel, except in a band beside its
  loop. A solid paint that only its coverage and opacity weigh is laid by runs
  too, and whether its samples are numbers is noted once a layer's row of
  tiles. The same bits as a pixel at a time.
- `GlyphColourLayers` and `TextAnimatorOpacity` file each outline the same way
  and paint glyph by glyph, each over the pixels its box reaches, a pixel at a
  time.
- A subpath whose box is past that reach from the region filed is not filed,
  nor walked for dashes. Rows of tiles are filed on the caller's threads from
  4096 segments, into the same lists at any count.
- A segment is listed where it comes within reach of the tile. The grid states a
  `pixel`, a power of two no side of an output pixel is longer than (an eighth
  of the tile's starting side, more where the axes' scales differ), so the lists
  stay the same through an octave; it is part of their key. Reach is half of it
  for a fill, as no further segment enters a pixel's square, and for a stroke its
  widest half width (twice at a square cap), or its widest band beside a loop,
  plus half of it: past that the box of the band holds none of the pixel.
- A segment wholly to the right of a tile's pixels adds the rows it crosses, a
  step at each end. Steps above or below all of them are a constant winding,
  steps level with them are listed, and opposite steps at one height cancel. One
  wholly to the left adds nothing.
- The margin on every comparison is `1/16 + 32 ε L` canvas pixels (`ε` of f32,
  `L` the largest coordinate), so nothing left out can round into reach on
  either device, nor a point at a tile's edge that reads the neighbour. The
  CPU sums windings in whole numbers, so its coverage is bit for bit the walk
  over every segment, in any region.
- The lists hold at most 256 words a tile of the region at the starting side
  (at least 262144 in all), a count no scale changes within an octave; a path
  too dense for that takes twice the side, and again, down to two tiles an
  axis. Past what the device binds, the render is refused by `placement`.
- The node's extent is still the whole canvas (a `Geometry` is not plan-time);
  what is made of it may be less (below).

**A picture wholly under an opaque one is not made** (`Op::states`). A node may
state, before it is made, its channel count, its colour state, and that every
pixel's alpha is exactly 0 or 1, and 1 on a rectangle: `Solid` (alpha 1 or 0);
`Still`, `PixelSource`, `MemoryFrameRead` and `GpuFrameRead` without alpha;
`FrameSourceRead` whose provider describes such frames
(`FrameProvider::describes`, held to: another frame is refused by `key`, its
plane offsets and strides apart); `Crop` and `Retime` of such a picture; a
`Composite` laid plainly over such pictures; and a `Sequence` whose playing clips
are all at full strength, unmoved and with no dip. The colour state is the one
ingest gives, HDR's too, from the description (`pipeline::entered`); an applied
gain map's is not stated. No other node states anything (the default), so a
timeline clip under `FlowFrames`, `Place` or a track grade covers nothing; nor
does a pinned one. A statement is asked for only under a composite that is made,
is Normal at opacity 1 and has `under`, `over` and no mask: `over`'s first, and
`under`'s only when `over` is opaque over what is asked.

A `Composite` does not read its `under` when it is Normal, at opacity exactly 1
(a curve's value at the render's time), with no mask, its `over` is stated opaque
over all that is asked of the composite, its `under` is stated, both have one
channel count, and the `under`'s colour state adds nothing to the `over`'s (no
more headroom, not unbounded where it is not, the same referred). Then `s = 1`
and `ab` is 0 or 1, so `(1 − ab)·Cover + ab·Cover = Cover` and `αout = 1`: the
picture is the one with `under`, on both devices, under the same key (a `-0.0`
of `over` on a negative sample may keep its sign). At an `ab` between, the sum
may round away from `Cover`, so such an `under` is made. The composite's report
says "covers what is under it"; what only lay under it has no report. Rectangles
and limits are planned as if nothing were covered. What only making a hidden
picture would refuse (a placement with no kernel, a sample that is not a number,
a colour profile that does not parse) is not raised.

**A picture is made where it can be anything but clear** (`Op::ink`). Planning
takes extents and rectangles from the payloads as before. A render first runs
what makes geometry, and what only that needs (nothing that reads a picture),
then works out forward, once, where every picture lies: a node that is read
only by nodes that take a short picture (`Op::takes_short`), and is no output,
has its rectangle cut to its ink:

- `VectorFill`, `VectorStroke`: the flattened path's box, cut to the canvas,
  grown by a canvas pixel for a fill and by the stroke's widest width and a
  pixel for a stroke (past every cap, join and aligned band). An inverted fill
  is the canvas.
- `Composite`: where its `under` lies, and where its `over` and its mask (if
  any) both do, so a fill under a stroke stays the size of the two.
- `Crop`, `AlphaToPlane`, `LumaToPlane`, `EncodedLumaToPlane`, `Channels`,
  `ToneMap`, `Expand`, `PeakLimit`, `HeadroomCeiling`, `DisplayToneMap`,
  `GamutCompression`, `EraseStrokes`, `GradeOps`: where the picture lies.
- `SetAlpha`: where the plane lies (the picture's own alpha is not used).
- `PlaneOpacity`, `PlaneContrast`, `PlaneCurve` that keeps 0 at 0,
  `MaskFromPlane` not inverted, `PlaneBevel`: where the plane lies.
- `PlaneCombine`: `Add` where either plane does, `Subtract` where `base` does,
  `Intersect` where both do.
- `PaintStrokes`, `PatternPaint`, `Smudge`: the strokes' box on the canvas.
- `Mix`, `ShutterIntegrate`: where any picture it mixes lies.
- `Place`, `Liquify`, `WarpGrid`, `Displacement`, `CornerPin`, `PlaneBlur`,
  `PlaneStrokeBand`, `PlaneOffset`: where the input's marks are carried to.
- A clear `Solid` (alpha 0): nowhere. It is not itself cut.
- Nothing there at all (an empty path, a shape off the canvas or outside the
  region) is one clear pixel: no rectangle is empty.

Outside the ink a picture's alpha (a plane's sample) is 0, and a cut pads with
0, so no sample that shows differs. A reader takes a short picture when it
reads what is missing as clear, and may ask for clear pixels round the marks: a
blur its reach, a scene's plane its widest tap. One that lets the colour under
a clear pixel through (`Op::shows_hidden`: `Crop`, the colour nodes) takes none
where a reader past it may show that colour, as `SetAlpha` does, or where it is
an output. Every other reader (measured effects, plug-ins, `Smudge`'s backdrop,
`Displacement`'s map) is handed the whole rectangle it asked for, and extents
do not change. The
`NodeReport`'s `rect` is what was made; the key says it was cut.

**On a device a stack's picture has from its first step the size it ends at.** A composite
whose samples one other alone reads, as that one's `under`, on the same device (a
mask whose shape only stands on it reads none, `Op::reads_no_sample`; no cache
hit, not kept whole) is a link of a chain, and on a device every link is made on
the rectangle of the chain's last. Each step still lays only where its `over` is,
so it draws on the picture before it in place, and a run of paths or stamps is
not broken. A step whose `under` cannot be taken over (the cache holds it) starts
from it inside its own pass; only a path's step copies it first. A chain is
as large as its own ink: a group laid on the page ends where the page takes it as
`over`, and stays the group's size. A link's `NodeReport.rect` is that one. The
CPU makes each step anew, so it makes it no larger than what it holds so far.

**A composite asks what it lays only where that can show.** A gradient is a
ramp the size of the page seen through the shape's coverage as the composite's
mask. Planning therefore works out, forward, where each picture can be anything
but clear (the same `Op::ink`, a drawn path by the box of its `PathLiteral`'s
knots and handles; anything else, its extent), and a `Composite` asks its `over`
and its mask only where both can: outside, `s = 0` and `under` is kept. What
they read is asked the same rectangle in turn, so every value made is exact on
its own rectangle and no reader pads it except the composite, with zeros. Where
the two never meet, one pixel is asked. Nothing is bounded where a node under
the `over` or the mask measures what it sees (`Op::exact`), or by the ink of a
pinned node.

Path contracts: `PathBoolean` and `PathOutlineStroke` emit one component per
shape, later loops `Join`ed, so their holes are holes; a boolean of `inverted`
operands states an `inverted` result where it is unbounded. `PathOffset`'s
positive distance grows the filled area and keeps each subpath's op, the fill
rule and `inverted`. A dashed stroke that would lay more than 262 144 dashes
and gaps is refused by `stroke.dashes`; an odd pattern repeats once, as SVG's
does. `PathLiveShape` takes `sides` in `3..=10000` and finite numbers.

A document's stack (`lower::document`): the canvas is always under it, so a
mask that reads pixels, or an `Adjustment`, reads the backdrop cut to the canvas,
a mask of shapes alone stands on the empty canvas (the same plane whatever
changes below), and a mask's fractions are of the canvas, in a comp too; a pass-through group's opacity and mask are a `Mix` of the
backdrop with the group's result; layer styles read a silhouette grown by zeros
to the widest style's reach; a field a layer's kind does not read
(`blend.mode`, `transform`, `styles`, `liquify`) is refused by name.
`PlaneBlur.sigma` and `Glow.radius` are `0..=1000` px, and `Smudge`/`Mixer`
strokes are held to a stroke plan's cover (`BrushStrokes::MAX_COVER`).

### Brushes and live strokes (F1, `live.rs`)

`PaintStrokes { canvas, colour, strokes, pen, dynamics, tip }` applies the pen,
then the dynamics, then lays the tip down. All coverage is one plan
(`color::mask_stroke`), whatever the tip:

- `Round`, `Square` and `Flat` are swept along the segments between dabs.
  `Bitmap { source, ink, angle_degrees, grain }` is a picture stamped at each
  dab: its longer side spans two radii, its ink is the alpha, the light or the
  dark of the samples as stored. The space between dabs is the caller's. A
  bitmap's strokes must state `softness: 0`.
- `grain` is a picture fixed to the canvas origin and repeated, `scale` canvas
  pixels a texel; it keeps `1 − depth·(1 − g)` of a dab's ink.
- `pen` is `Unstated`, or one `PenState` (tilt, azimuth, rotation, speed) a
  dab with a `PenResponse`: how tilt and speed scale the radius and pressure,
  and what turns the tip (`Fixed`, `Azimuth`, `Rotation`, `Travel`).
- Within a stroke the dabs combine by their maximum, and strokes by screen, as
  a brush mask's do. All of a node's strokes may cover at most
  `BrushStrokes::MAX_COVER` frames, under every tip.
- The picture holds `colour` everywhere; only its alpha ends with the paint.

`live::LiveStroke` paints one more stroke while it is drawn, for `Paint`,
`Erase`, `Smudge` and `Mixer`. It is the caller's checkpoint: `begin` takes
the node with its finished strokes, `stamp` takes the next dabs and returns
the changed rectangle with the node's picture on it, `finish` returns the node
with the stroke in it. A pixel equals the full replay bit for bit. The state
is held in 64-pixel tiles, made when a dab first reaches them. The first dab
is provisional: a stroke of one dab is a dot, and the second dab replaces the
dot by a segment, so its rectangle is part of the second update. A refused or
cancelled stamp changes nothing. A host pins the returned picture on the brush
node and renders that rectangle.

`begin` takes where the state is held (`LiveDevice`). On the CPU it is the
oracle's `f64`, bit for bit. On a GPU session (`gpu::live`, `ops/live.wgsl`)
it is `f32` in 256-pixel pages, one storage buffer each, held to the parity
bar of the brush kernels. A stamp there uploads its new segments, records one
dispatch a page (two where the page is new), submits and returns: nothing is
read back and nothing waits, so an update's picture may still be in the making
when it is handed to a render on the same session, which runs after it. The
colours a smudge or a mixer picks up are still worked out on the CPU, one read
a segment. A bitmap tip's pictures go up with every stamp. Live pictures do
not pass the render's check for numbers that are not finite.
`LiveStroke` is `&mut`: which thread owns it is the caller's.

## Time, comps, timelines, effects, motion, audio, animators

All images are linear PixlRGB. Nodes that look across frames ask their
input at a stated window of times (`Op::times`), so what they see is in the
payload. Resources gained `frame_sources: HashMap<String, Arc<dyn FrameProvider>>`
(`frame(source_time) -> Image`, `duration()`, `size()`; each frame must state
its colour or `FrameSourceRead` refuses it) and `audio_sources: HashMap<String, Arc<AudioValue>>`.

### Time (`nodes/time/`)

| Kind | Ports | Payload | Reach / exact | Replaces |
|---|---|---|---|---|
| `FrameSourceRead` | none | `key` | Whole; time-varying | `video::FrameSource` + PNG bridge |
| `Sequence` | `clip0…` Image (optional) | `canvas`, `colour`, `clips: [{start, duration, opacity, transition_in, transition_out}]`, each end an `EdgeTransition` (`Cut`, `Crossfade { duration }`, `DipToColour { duration, colour }`, `Wipe { duration, degrees, softness }`, `Slide { duration, side }`, `Zoom { duration, scale, resampler }`) | rect; only clips covering `at` are planned | `video::VideoTrack` |
| `FrameBlend` | `source` | `frames`, `step`, `decay` | rect; times `at − k·step` | `effects::EchoEffect` |
| `ShutterIntegrate` | `source` | `span`, `samples` | rect; samples centred on `at` | comp's shutter averaging |
| `Switch` | `input0…` | `inputs`, `selector` (Step curve) | only the chosen input planned; a wire | structure over time |
| `TemporalDenoise` | `current`, `previous` | `strength`, `sigma`, `step` | rect | `clipfx::TemporalDenoise`; `sigma²` must be a normal `f32` |
| `Retime` (extended) | `source` | `offset`, `speed` (a `Speed`: `Constant`, or a `Ramp` of keys over output time; signed: 0 hold, negative reverse), `clamp` | rect | clip speed, reverse, freeze |

`TimeRemap { seconds }` shows its `source` at the stated second, so a curve on
it is an editor's time remapping (rounded to 1/705 600 000 s, of which every
frame rate's frames are whole numbers).

A hold is `Retime` with speed 0. A `Sequence` row's transitions are its two
`EdgeTransition`s: a linear ramp from each end (the alpha is the lower of the
two ramps) and a dip shows its colour at `1 − ramp` of its **own end only**
(a dip at one end and a crossfade at the other do not dip at both).
A `Wipe` runs a straight edge over the canvas and touches only alpha, a
`Slide` moves the clip in from a side by whole pixels, and a `Zoom` scales it
about the canvas's centre while it fades. At a tail each runs backwards. **A
push is two slides**: the arriving clip from one side and the leaving clip,
overlapping it in the same `Sequence`, to the other, over the same time. A
`Timeline`'s clips may not overlap on one track, so there a push takes two
tracks. Two zooms of one clip may not overlap. On the device a clip that is
wiped, slid or zoomed *at that time* has no kernel; the rest of the track's
life has one.

**Speed as a curve.** A ramp's keys are joined by lines, and the source time
is the exact integral of that (`Speed::passed`), in rationals, so frame `k` of
a ramped clip is the same instant however it is asked for. A `Timeline` clip's
keys are at clip time; the lowering moves them to track time, and a ripple
moves them with the clip.

**`FlowFrames`** goes between a source and its `Retime` and makes the frames a
slow clip lacks: `{ rate, last, block, search }`. On one of the source's frames
it is that frame, whole; between two it moves each along the block motion from
the earlier to the later and mixes what meets. It explains motion only: an
uncovered background or a cut shows as a mix of the two. The cost grows with
`search²`, paid once a pair where there is a cache ([Cache](#cache-cachers)).
A `Timeline` clip asks for it by `between: Flow { rate, block, search }`.
`transition::fade_curve` and `transition_curve` remain for audio gains and a
`Composite`'s `opacity`; `transition_curve` takes `Interp::EqualPower` as any
other. An `AudioClip` states its `fade_shape` (`Linear` or `EqualPower`, which
sets the `interp` of its fade curve; equal-power fades may not overlap). A clip's source time is a `Retime` in its own chain, so
its opacity, geometry and transition curves share the track's clock.

### Lowerings (`lower/`)

`graph_from_comp(comp, library, namespace)` / `graph_from_comp_with(.., &CompOptions { camera, audio, master, cuts, shadows })`:
the comp and every comp under it are first checked as `export_lottie` checks
them (cycles, self-mattes, animation and shutter ranges; refused by field, a
cycle by `graph`), nesting is at most 16 and a lowering at most 65536 layers,
a nested comp's counted at every reference.
layers become `Constant` scalar nodes (animation as `Curve::Keys`, expressions as
`Curve::Expr` over their named nodes), `Transform3` chains through the `parent`
port, `Matrix4` for a stored 4×4, `Place` (Perspective with a camera), optional
per-layer `ShutterIntegrate`, `Composite` with the matte on `mask`
(`AlphaToPlane` or `LumaToPlane` with PixlRGB luma weights, `PlaneInvert`),
nested comps as `Subgraph`. Output `"image"`; render it with `roi = (0,0,w,h)`.
`graph_from_timeline(timeline, namespace)` (titles lower through the document `Text` content; the output is a `Crop` to the canvas, as a comp's is) / `graph_from_timeline_with(.., Some(TimelineAudio), Some(&GraphMaster))`
(a stated master takes `"image"` through [master.md](master.md#a-master-on-any-graph-srcgraphlowermasterrs)):
a `Sequence` per track composited bottom-up, track grades as `GradeOps` chosen
by a `Switch`, audio clips as `AudioSource → AudioGain → AudioMix`; outputs
`"image"`, `"audio"`. Keys for the caller's resources: `frame_source_key`,
`still_key`, the audio clip's `id`. An export is `frame_times` + one render per
time + `export_manifest`. `curve_from_track` / `curve_from_bezier` / `param_curve`
are the one keyframe conversion.

### Effects, motion, audio, animators

| Kind | Ports → out | Payload (short) | Reach |
|---|---|---|---|
| `Glow` | Image → Image | `radius` (σ px, 0..=1000), `strength`, `colour?` | `⌈3σ⌉` each side (the `color::detail` Gaussian, mirrored edge) |
| `Glitch` | Image → Image | `amount`, `seed` | the output's rows at full width (the shift wraps) |
| `LightRays` | Image → Image | `direction`, `length` (0..=4096), `strength` | `length` along the direction (+1) |
| `LensFlare` | Image → Image | `centre` (frame fractions), `strength`, `ghosts` (at most 64) | the output plus the one pixel at `centre` |
| `MeshWarp` | Image → Image | `cols`, `rows`, `offsets` | the largest control offset × frame size (+1) |
| `FractalNoise` | Image → Image | `seed`, `octaves` (1..=32), `scale`, `gain`, `animation` (`Still`, `PerFrame { fps }`) | the output only |
| `Displacement` | Image, `map` Image → Image | `scale` | image: `scale/2 + 1` (the map's R and G are clamped to 0..=1); map: the cells under the output |
| `ChromaKey` | Image → Image (key as alpha) | `key`, `tolerance`, `softness` | Whole |
| `Keyer` | Image → Image (despilled colour, matte as alpha) | `settings` (the whole `keying::keyer` stack, run once; the matte alone is `AlphaToPlane` of it) | Whole (grain keyed by pixel index) |
| `OpticalFlow` | frames → Plane(Flow) | `component`, `block` (`1..=256`), `search` (`0..=256`), `step` | Whole |
| `FlowFrames` | Image → Image | `rate`, `last`, `block`, `search` | rect on a frame, Whole between two |
| `PlanarTrack` | frames → Measurement `Vec<[[f32;2];4]>` | `frames`, `step`, `initial`, … | Whole |
| `Stabilise` | frames → Transform | `frames`, `step`, `block`, `search`, `smoothing` | Whole |
| `CornerPin` | Image → Image | `src`, `dst` | Whole |
| `MaskStabilise`, `MaskTransport` | frames (+masks/mask) → Plane | window + flow params (`flow_block` 1..=256, `search` 0..=256) | Whole |
| `AlphaToPlane`, `LumaToPlane`, `Matrix4` | Image → Plane; → Transform | none; `matrix` | rect |
| `BlendRange` | Image → Plane | `space`, `weights`, `range`: Photoshop's Blend If for one channel of a picture; a clear pixel shows in full | rect |
| `Boxes` | Image `under` (optional) → Image | `width`, `height`, `boxes`: rounded boxes, borders and drop shadows by formula (below) | rect |
| `Sprites` | `under` Image?, `pictures` Image… → Image | `width`, `height`, `resampler`, `sprites` (`picture`, `part`, `transform`, `opacity` each) | `under`: rect; pictures: Whole |
| `Shapes` | Image `under` (optional) → Image | `width`, `height`, `shapes` (`path`, `fill`, `stroke`, `opacity` each): filled and stroked paths as one node (below) | rect |
| `SetAlpha` | Image (+ `plane`) → Image | none: the plane as the picture's alpha, or opaque without one | rect |
| `Mix` | Image `under`, Image `over` (+ `mask`) → Image | `opacity`: `under` moved toward `over` by `w = opacity × mask`, colour and alpha, premultiplied | rect |
| `AudioSource` | → Audio | `key`, `window` | block `[at, at+span.duration)` |
| `AudioUnit` | Audio → Audio | a unit of the runtime ([audio.md](audio.md)) | refused in a `render`; played by `graph::audio::compile` |
| `AudioMix`, `AudioResample`, `AudioGain`, `AudioDuck`, `AudioEq`, `AudioPeaks`, `AudioLevel` | Audio → Audio / Measurement / Scalar | see docs on each | — |
| `TrimPath`, `MorphPath`, `PathPoint`, `RepeaterTransform` | Geometry/Transform | see docs | — |
| `PathAlong` | `path` Geometry → Scalar | `distance` (pixels of arc along the first subpath, held at its ends), `read` (`X`, `Y`, `Angle`): a path as a motion curve, read by a `Driven` parameter; `Angle` is the tangent in degrees from +x, y down, -180..=180 | — |
| `TextAnimator` | `path` Geometry, `glyphs` Glyphs → Geometry | `range_start`, `range_end`, `feather`, `offset`, `rotation_degrees`, `scale` (per-glyph weights from `anim::char_weights` over the text's characters; each glyph turns and scales about its laid-out anchor; the contours each glyph owns are counted once a layout; animate the numbers by curves; the old opacity multiplier needs a picture and is not here) | — |

`SvgFilter` (`source` Image, `image…` Image → Image) is one SVG `<filter>`:
`region` and `steps` (a primitive, its subregion and its space each), lengths in
canvas pixels. It computes on premultiplied RGBA with sRGB primaries held to
`0..=1`, so nothing past sRGB's range passes through it. Its extent and reach
are its whole region. On the CPU a step computes only what its readers and the
asked rectangle read of it, each sample as the whole region's has it, so a
region render is the full render cut; flood, offset, blend, composite, merge,
colour matrix and transfer work a row at a time (the source read, the moves
between the spaces and the result once a run of equal pixels; an offset by
whole pixels copies rows), and the Gaussian (`⌈3σ⌉` taps,
an axis after the other) sums in `f64`, tap after tap, a strip of 128 pixels or
columns through every tap before the next, each source sample widened once (down
the columns, a ring of the `2⌈3σ⌉+1` rows an output row reads, a strip wide, a
thread's own). It leaves out the taps that only read clear, and a source with no
colour (`SourceAlpha`, a shadow) has its alpha alone summed: the taps are finite
and not negative, so the three colour sums are +0. Region pixels
× steps at most 2²⁹. On the GPU it has a pass a primitive (`svg_filter`) when
every primitive is one of `feFlood`, `feOffset`, `feGaussianBlur`,
`feColorMatrix`, `feComponentTransfer`, `feBlend`, `feComposite` and `feMerge`
(so a drop shadow too); with `feMorphology`, `feTile`, `feImage`,
`feDisplacementMap`, `feConvolveMatrix`, `feTurbulence` or lighting the node is
the CPU's.

`Boxes` draws `boxes` in order on a `width` × `height` canvas, over `under` cut
to it (clear without one). A box is `rect` (`[x, y, width, height]`), `radii`
(top left, then clockwise; overlapping ones shrink together, CSS Backgrounds
5.5) and any of `fill`, `border` (`widths` top then clockwise, `colour`) and
`shadow` (`offset`, `sigma`, `spread`, `colour`). Each box lays its shadow
(outside the box only), fill and border, Normal. Colours are working linear with
straight alpha, the picture SDR display-referred: a scene-referred or grey
`under` is refused by `inputs`. Lengths follow the render's scale.

The numbers are formulas, part of what the node is:

- coverage is the exact area of the pixel's square inside the rounded box (a
  product of spans, less each corner's part past its quarter ellipse); a border
  is the outer box's less the inner's, whose radii are the outer's less the
  widths beside the corner, so ellipses where they differ;
- a shadow is the box offset and grown by `spread` (radii as CSS `box-shadow`
  grows them) under a Gaussian of `sigma` (`0..=1000`) at the pixel's centre:
  the product of two error-function differences where no corner reaches, and
  the top and bottom corner rows each summed in 8 strips (Evan Wallace's
  method), cut to `centre ± 4σ`; the error function is Numerical Recipes'
  `erfcc`; it is not drawn past its box grown by `4σ`, and at `sigma` 0 it is
  that box's coverage.

The CPU bins boxes to bands of 32 rows and visits only each box's own pixels.
The GPU lays every 32 × 32 tile of the output from one table (`tpl_tiles.wgsl`),
in f32, held to `Warp`'s bar. A render whose boxes touch more than 2²⁴ tiles
between them is refused by `boxes`.
`Sprites` lays pictures at many places as one node: bit for bit, on the CPU,
what a `Place` then a `Composite` (Normal, the sprite's `opacity`) of each in
order makes over `under`, or over nothing.

- `picture` numbers the edges of `pictures` from 0, refused past them by
  `sprites[i].picture`. `part` is the part of that picture's canvas drawn (an
  atlas cell), as a `Crop` of it first; its top left is the point (0, 0) that
  `transform` maps. `null` is the whole picture.
- `transform` is `[a, b, c, d, e, f]`: `x' = a x + c y + e`,
  `y' = b x + d y + f`, canvas pixels to canvas pixels, finite and invertible;
  at the identity the samples are copied. `opacity` is `0..=1`.
- The picture is `width` x `height` and always has an alpha plane; what falls
  outside is not drawn. Lengths and parts follow `RenderRequest::scale` as
  `Place`'s placement and `Crop`'s rectangle do.
- Its channels are `under`'s, else the first drawn sprite's. Grey on colour is
  three equal channels; colour on grey is refused by `sprites[i].picture`.
- A sprite at opacity 0, or outside what is asked, costs nothing. The CPU bins
  the sprites to rows of 32 pixels and lays each row's in order, a row a unit of
  work.
- On the GPU its sprites are layers of the run of stamps (below), with the same
  parity. A grey picture on colour has no kernel. A run binds few pictures, so
  sprites that alternate between many take a dispatch at each change past them:
  an atlas (many parts of one picture) takes one.

`Shapes` draws many paths as one node: bit for bit, on the CPU, what a
`PathLiteral`, a `VectorFill` or `VectorStroke` and a `Composite` (Normal in
linear light, the shape's `opacity`) of each in order makes over `under`, or on
clear. A shape's fill is laid first, then its stroke.

- `path`, `fill` and `stroke` are those nodes' fields, refused as they refuse
  them, under `shapes[i].…`. A `Pattern` paint is refused: it reads a tile.
- The picture is `width` × `height`, SDR display-referred, and always has an
  alpha plane; a scene-referred or grey `under` is refused by `inputs`. Lengths
  follow `RenderRequest::scale` as the vector nodes' do.
- A shape outside what is asked is left out before it is outlined or named. The
  CPU bins the layers to rows of 32 pixels and lays each row's in order.
- On the GPU the node is one run of paths (more only where its records pass a
  binding). With a cache, the node's outlines and words are one entry under its
  payload's digest, and the node's uid notes which was last. An edited payload
  starts from that one: each shape still in it (by its place, else by its
  digest) keeps its outline and words, so an edit of one shape outlines and
  files one. Words filed by other tiles (a zoom past an octave, a pan that
  cuts a shape anew) are an entry a path, under the shape's digest and the
  tiles (`vector_tiles::Grid::key`). A pan or a zoom within an octave files
  none, and a frame with nothing to file hashes and locks a few times in all.
  Shapes are not shared between nodes.
- An edit of `/shapes/{i}/opacity`, a knot's point, a solid colour or a stroke's
  width or opacity is a typed patch, with no JSON of the node.

`Glow` and `LightRays` screen their light over linear samples: `1 − (1 − x)(1 − y)`
while neither passes 1 and `max(x, y)` above it, so a highlight is never
darkened; a negative light adds nothing and leaves the sample as it is.

Parameters that size an allocation or a loop are bounded and refused by field:
`Glow.radius` 1000, `LightRays.length` 4096, `LensFlare.ghosts` 64 and
`FractalNoise.octaves` 32.

A window (`frames` of `PlanarTrack`, `Stabilise`, `MaskStabilise`,
`MaskTransport`) is `1..=4096`; a block is `1..=256` and a search radius
(`search`, `search_radius`) `0..=256` wherever one is stated.

**Audio interval.** `RenderRequest.span` is `RenderSpan::Instant` or
`Interval { duration }`, passed through `PlanCx::span` and `Op::times`. A render
of `Interval` at `at` makes the audio block `[at, at + duration)`; `AudioSource`
and `AudioGain` (which samples its `gain` Scalar port every `step` across the
block) refuse `Instant` by field `span`; every other audio node keeps its
input's length. The span is part of every node's cache key. `AudioLevel`'s
window is the span a comp with an `audio` expression renders at.

**Edit algebra** (`nodes/time/sequence_edits.rs`): `split_clip`, `trim_clip`
(ripple or not) and `roll_edit` take a graph and a `Sequence`'s uid and return
`Vec<Edit>` (`ReplaceNode`s, plus `AddNode`s for a split's copy of the clip's
chain down to its `Retime`), validating the whole new track first and refusing
by field. They replace `video::{split_clip, trim_clip, roll_edit}`. A trim
keeps every instant's picture (the `Retime` stays; a freeze's clamp only
widens); a ripple moves later clips with their content (`offset −= delta·speed`, a ramp's keys by `delta`);
a split never changes a frame (a freeze stays frozen on both sides). A split
whose derived ids are taken (a second split at one track time, after clips
moved) derives others.

## The convert pipeline (`nodes/pipeline/`, `lower/convert.rs`)

`convert`'s stages as node kinds. Images are linear PixlRGB (1.0 = 203
cd/m²), alpha apart; a source ingests through `SourceColour` (`Embedded`
refuses an untagged file and an HLG one; `Stated { space }`; `Hlg {
display_peak_nits }` for HLG pixels, whose OOTF needs the peak); only the
sinks round, once. A source's size is read from its header at plan time
and held at eval (`Invariant` if the decoder made another). Files come
from `FileSource::Path` or `FileSource::Key` into `Resources::files`;
model sessions from `Resources::model_sessions`.

A developed RAW's image carries its **camera planes**
(`ImageValue::planes`: `ImagePlanes::Frame` or `Camera(CameraPlanes)`, its
`to_frame` mapping the white-balanced camera values straight to PixlRGB),
built once by `ImageValue::new(…).on_planes(p)`. Ops that only move or cut
pixels keep them (`Place`, `LensCorrection`, `Framing`, `Resample`); every
op that mixes colour makes `Frame`. A lens correction or a lateral CA in
`ChannelPlanes::Camera` reads them, refused on a `Frame` image.

**Region-sized reach.** Every decoder ingests only the plan's rectangle
(the file is decoded whole; the cut is before the move to linear light).
`RawDevelop` at `RawResolution::Full` runs a learned demosaic only under
the rectangle (`raw_scene::CutFor`; bit-exact, as `convert`'s region).
`Framing` reaches exactly the source rectangle its region reads, turned back through its orientation
(`FramingPlan::source_rect`); `Resample` reaches the rows and columns its
kernel's support touches (`ResizeWindow::serving`, `resize_f32_window`),
so a region of interest equals the full render cut. `RawDecode` reads the
whole sensor (LibRaw's unpack has no window).

| Kind | Ports → output | Payload | Reach | Exact | Replaces |
|---|---|---|---|---|---|
| `DecodeFile` | → Image | source, input, colour, gain_map (`Base`, `Apply { headroom_stops }`), scale (`DecodeScale::Full`, `Reduced`) | Whole | yes | `decode_cut`, `apply_gain_map`, the ingest |
| `SourceMetadata` | → Measurement(`Meta`) | source, input | — | yes | the metadata carried to a sink |
| `RawDecode` | → Mosaic | source, dng_opcodes, frame (`RawFrame { crop, resolution, upright }`) | — | yes | the reader half of `raw::to_pixels` (OpcodeList1/2 run here) |
| `MosaicDenoise` | mosaic → Mosaic | denoise (`MosaicDenoise`: model, noise) | Whole | no | `RawMode::Scene::mosaic_denoise` (the mosaic in linear reference values, levels 0 and 1, the read area denoised; a develop of it is the Scene develop's to the bit) |
| `RawDevelop` | mosaic → Image | mode (`Clamped {…}`, `Scene {…}`, no mosaic denoise), colour | Whole | no with `denoise` | `raw::develop_sensor` in convert |
| `RawEmbeddedPreview` | → Image | source, colour, scale | Whole | yes | `RawMode::EmbeddedPreview` |
| `JpegReconstruct` | → Image | source, colour, step | Whole | yes | the enhance chain's `JpegReconstruct` step |
| `MasterCacheSource` / `MasterCacheSink` | → Image / image → Encoded | source, key, settings / key, original, effort, threads, source, settings, decoded_upright, warped, synthesised | Whole | yes | `InputFormat::MasterCache`, `Encode::MasterCache` |
| `Enhance` | image → Image | steps (`Model`, `Upscale`; `Srgb` or `PixlRgb` model space) | Whole | no | `enhance::run_models`, `Resampler::Ai` |
| `LensCorrection` | image → Image | lens, channels | the warp's source rectangle | yes | `ConvertRequest::lens` |
| `Retouch` | image → Image | retouch (space, steps: clone, heal, patch, move, fill, remove, red eye, pet eye, catchlights), channels | what the live steps read (`RetouchGeometry::needs`) | yes | `ConvertRequest::retouch` |
| `ToneMap`, `Expand` | image → Image | operator, mode, peaks / operator, peak_nits | per pixel | yes | `ColourPolicy::ToneMap`, `Expand` |
| `PeakLimit` | image → Image | peak_nits, limit; on the final pixels, after a resize | per pixel | yes | `ColourPolicy::Expand`'s limit |
| `MasterLook` | image → Image | look (`Pixl { version }`, `ProfileTone { points }`) | per pixel | yes | the master's look and DCP tone curve |
| `MasterGuard` | before, image → Image | — | per pixel | yes | the master's guard after each grade stage and layer composite ([colour.md](colour.md)) |
| `HeadroomCeiling`, `DisplayToneMap`, `GamutCompression` | image → Image | peak, ceiling / peak / target, reach | per pixel; Whole when measured | as reach | the master's egress steps; `GamutCompression` with a `Stated { primaries }` target is `ConvertTo`'s `Compress` (the final guard first, its count on the line) |
| `Framing`, `Resample` | image → Image | framing / width, height, resampler (not `Ai`) | the warp's source rect; the kernel's support | yes | `framing`, `PixelSpec`'s resize |
| `Measure` | image, metadata?, weights? (plane, on the image's rectangle, `0..=1`) → Measurement(`ImageStats`) | measure, signal (`Some` exactly with `at: Output`: the values a sink would write in it) | Whole | yes | `ConvertRequest::measure` |
| `InspectPlane` | image → Plane (Weight) | inspect (`Headroom { stops }`, `GamutWarning {…}`) | per pixel | yes | `Inspect::Headroom`, `GamutWarning` |
| `GradeProbe` | image → Plane (Coverage, Key) | stages, plane (`Group { group }`, `Qualifier { qualifier }`) | the grade's reach | yes | `Inspect::GroupMask`, `QualifierKey`, the grade probe |
| `PlaneImage` | plane → Image | — | per pixel | yes | a plane shown beside the render |
| `ImageAnalysis` | image → Measurement(report) | analysis (`Segment(SegmentFrame)`, `PromptEmbedding { encoder, guide }`, `Faces(FacesFrame)`, `Upright`, `LateralCa`, `HealSource`, `Focus { band }`, `MotionBlur { max_length }`, `LookAlike`) | Whole | no | `segment`, `prompt_embedding`, `faces`, `suggest_upright`, `suggest_lateral_ca`, `suggest_heal_source` on a graph image; the culling measures ([below](#culling-measures)) |
| `PromptSegment` | embedding → Measurement(`PromptSegmentReport`) | request | Whole | no | `segment_prompt` |
| `MaskMeasure` | mask, compare*, depth? → Measurement(`MaskMeasureReport`) | threshold, compare (one per plane), boundary_tolerance, depth (`Some` exactly with a depth plane) | Whole | no | `measure_mask` on planes |
| `RawNoise` | → Measurement(`RawNoiseReport`) | request | — | no | `raw_noise` (reads its own file: the photosites before any develop) |
| `EncodeFile` | image, metadata? → Encoded | encode, signal (`Sdr(SdrSignal)` with `SdrSpace::Source` for Preserve, `Hdr { transfer, peak_nits, limit }`, `Linear { space }`), depth, dither, alpha, metadata, reset_exif_orientation | Whole | yes | the egress, depth stage and encoders |
| `EncodeGainMapFile` | base, alternate, metadata? → Encoded | encode, base (`SdrSignal`), …, map (`GainMapSpec`, range `Stated { gains, hdr_capacity_max }` or `Fitted { ceiling_nits: Option }` — the stated ceiling, or the alternate's own headroom; capacity measured on the alternate, base alone above nothing), base_white_nits, alternate (`Pq`, `Hlg`) | Whole | yes | UltraHDR JPEG and AVIF `tmap` writing |

Output sharpening is a `GradeOps` with one `Sharpen`. `write_encoded_file`
writes an `Encoded` atomically. The byte-exact transcodes stay outside the
graph: `pixl_engine::transcode`.

`graph_from_convert_request(request, &SourceInfo, namespace)` lowers a
request over what `probe` found, in `convert`'s order: source, enhance,
lens, retouch, the policy's operator or the master's look, the grade
(`mask_to_nodes` for masked layers), framing, resize, output sharpening,
measure, the master's way out (ceiling, display tone map, gamut step; SDR,
base and map, PQ, linear, extended linear P3, as `master::output_for`
picks), an `sdr` rendition, inspection planes (extra outputs `inspect`,
`measure`), the sink. A region is returned as `RenderArea::Region`, the
render's roi. Refused by field: an `hdr` white other than 203, a region's
`margin`, `upscaler`/`Resampler::Ai` (an `Upscale` step), a masked or blended layer
in `sdr.grade`, a colour channel count other than the source's.
`Resize::Scale` is of the frame as planned where it is applied (a reduced
decode, a preview, a crop, framing, a lens or an upscale). Grade layers and
masked groups lower to `LayerMix`. A ToneMap remaster into PQ/HLG above
203 cd/m² states its headroom (a `PeakLimit`). **Overlays** lower to
`Still` (the raster in `Resources::stills`; untagged is sRGB) →
`Transform3` → `Place` → `Composite` in output pixels, after output
sharpening. The master's **companion** is a second output `companion`
(Resample to its longest side, never enlarged → `DisplayToneMap` →
`GamutCompression` P3 → 8-bit P3 `EncodeFile`; refused by `colour.companion`
for grey, with `inspect`, for `MasterCache` or with a region). A layer's
mask, a group's mask and a qualifier's key are `GradeProbe` planes; a plane
**beside** is `PlaneImage` → the render's framing and resize → output
`beside` (F32 only, refused by `inspect.depth`). HLG is read from
`SourceInfo::transfer` (`SignalTransfer::{Sdr, Pq, Hlg}`, which replaced
`is_hdr`), never from text. `render_convert_request(request)` validates,
probes, lowers, renders and writes, and **`convert` is that call**
(returning `ConvertGraphReport`: what was written and the render's
report). `convert_pixels` and the old
executor (`apply::run`, `run_float`) are gone; the byte-exact transcodes
are `transcode`'s.

Not Mosaic → Mosaic nodes, and why: the mosaic denoise reads no white
balance (it runs before it), so none is stated; the **defect repair** runs
inside the banded mosaic step after the white balance, its threshold in
balanced units; **OpcodeList1/2** run inside the DNG reader (List1 on the
stored values before the LinearizationTable, possibly trimming the frame),
which a linearised `Mosaic` cannot hand back — `RawDecode::dng_opcodes`
chooses each list.

**Analyses read one frame** (`src/analysis_frame.rs`): `LinearFrame`,
linear PixlRGB `f32`, oriented and through the lens, and its camera planes.
The file calls build it with `read_file`; `ImageAnalysis`
with `LinearFrame::of_image` (whole, at the origin, SDR — else refused by
`inputs`). A graph embedding is recorded unturned (`Orientation::Normal`).

## Around documents: layered files, layout, design, expansion, multi-still, print, queries

All of this sits on the graph as lowerings, edit builders and pure queries;
nothing here keeps state between calls.

### Layered files (`lower/layered_files.rs`)

`graph_from_psd`, `graph_from_gif`, `graph_from_tiff` return a `LayeredGraph`
(`graph`, the decoded pictures keyed for `Resources::stills`, and `notes`:
everything skipped, never silently). A PSD layer is `Still` → `Place`
(translation, Nearest) → `Composite` whose `Blend` states the caller's
`blend_space` (`GradeSpace::Encoded`, so Photoshop's sRGB-encoded blending is
stated, not pre-flattened; alpha still mixes in linear light), masks are
canvas-sized `MaskRaster` planes, isolated groups are `Subgraph`s,
pass-through groups are inlined, their opacity and mask a `Mix` of the
backdrop and the result. A greyscale layer is mixed onto a transparent canvas
first (it blends as three equal channels, and keeps its grey profile on the
way in). `"image"` is the document's canvas, clear where no layer lies.
Groups nest 16 deep at most, `Subgraph`s 64. An adjustment layer is an `Adjustment` of what
is below it (`decode/psd_adjust.rs`): Levels, Curves (the natural spline through
the file's points, as 256 codes), Exposure, Invert, Posterize, Threshold,
Gradient Map, Channel Mixer and Selective Color, on the encoded values of
`blend_space` (exposure in linear light). What else a PSD states is in
[import.md](import.md#psd-in-full). Layers clipped to a picture layer
or a group, adjustments among them, are drawn on it made opaque and take its
alpha back (`SetAlpha`); the whole then has the base's blend, opacity and mask.
That is Photoshop's own default: a layer that states otherwise (`clbl`), a
pass-through group others are clipped to, and a layer clipped to an adjustment
(drawn unclipped) are noted. Adobe publishes no formula for
Brightness/Contrast, Hue/Saturation, Color Balance, Black & White, Vibrance,
Photo Filter and Color Lookup, so those are noted and left out. A GIF is one `Still` per frame under a
`Sequence` with exact `Time::new(centiseconds, 100)` durations and disposal
applied by the decoder; a zero delay is the caller's `zero_delay`. A layered
TIFF is its pages as Normal composites, reduced-resolution directories left
out. `convert` keeps its own flat decode of PSD and TIFF
([formats.md](formats.md)); the two PSD readers walk one layer tree.

### Layout, design, expansion, queries

| Function | Result | Replaces |
|---|---|---|
| `layout::layout_edits(graph, resources, root, canvas, at, run)` | `Vec<Edit>`: `/scale`, `/translate` on each leaf's `Transform3`, `/rect` on a clipped frame's `Crop`; leaves are node `Uid`s | `apply_layout`, `LayoutCache`, `resize_frame` |
| `layout::layout(scene, root, run)` | `LayoutReport` (rects keyed by frame name or leaf `Uid`) | the cached solver |
| `design::token_edits(graph, tokens, mode, bindings)` | `Vec<Edit>` setting each bound leaf from a token | `apply_bindings` |
| `design::instantiate_component(main, output, overrides)` | a `Subgraph` node + `OverrideReport { applied, dangling }` | `instantiate` |
| `design::{reset_overrides, push_overrides_to_main, detach_instance}` | edits (pure) | the document-bound variants |
| `design::token_usage(graph, tokens, modes, bindings, token)` | `TokenUsage`: the bindings using the token (`direct`, or by an alias in a stated mode) and its value in each mode | — |
| `design::aspect_margins(canvas, ratio, [align; 2])` | the `Margins` that grow only the short side, to the other times the ratio rounded up; an odd spare pixel of `Centre` goes right or below | — |
| `design::network_edits(graph, nodes, change)` | a `SetParam` of `/network` per node: move a point (handles with it) or a handle (`Free`, or `Angle` / `AngleAndLength` with a stated second segment), insert a point by de Casteljau, remove a point (`Delete` its segments, or `Join` its two) | — |
| `design::network_to_nodes` | `VectorNetworkPaths` (+ fills/strokes) in a `LowerBuilder` | `network_to_layers` |
| `expand::expand_canvas_edits(graph, old_canvas, margins)` | `Vec<Edit>` moving every positioned payload (table `MOVERS`); layer `Transform3`s behind a `Place` take the margins; origin pictures read by a non-`Place` get an inserted `Place`; `Subgraph`s inside (a `TileImage`'s cell keeps its own canvas and the lattice moves); `MaskDepthRange` and an expression-driven `translate` are refused by field | `expand_document` |
| `query::GraphView`, `hit_test_bounds`, `hit_test_exact`, `snap_candidates`, `snap_point`, `artboard_roi` | bounds, hit tests, snapping and artboard crops from `plan::Run::extent`, the graph checked once for all the layers of a question | the session's queries (history, snapshots, project I/O stay with the host, decision D2) |

`layout`'s `Hug` on a vector layer is its shape's box, not its canvas
(`layout.rs`, "Stated rules"). A token set naming two variables alike is
refused by the second's `name`.

Components are `Graph`s; an instance is a `Subgraph` node, overrides are
`Edit`s on its inner graph (`ProjectFile`/`Page` I/O is not migrated). Variants
are separate component graphs or a `Switch`; slots are `SubgraphInput`s.

### Culling measures

`ImageAnalysis`'s `Focus`, `MotionBlur` and `LookAlike` (`src/analyze/cull.rs`)
are numbers of one luma plane, BT.709's weights on the sRGB-encoded values of
the frame (whole, SDR, at the canvas origin, as every analysis reads it). None
holds a threshold: the caller says what is sharp, blurred or alike.

- **`Focus { band: [fine, coarse] }`** → `FocusReport`: the variance of the
  4-neighbour Laplacian over the pixels with four neighbours, and the mean
  square of `G_fine − G_coarse` (the engine's Gaussian, mirrored edges,
  `0 < fine < coarse <= 100` px). Both rise with contrast and noise too: they
  rank frames of one scene.
- **`MotionBlur { max_length }`** → `MotionBlurReport`: from **gradients**,
  not the spectrum. The angle is the direction of least gradient energy
  (structure tensor), in the grade's `MotionBlur` convention, with its
  `coherence`; the length is the lag in `1..=max_length` (`2..=500`) where the
  autocorrelation of the derivative along that direction is lowest (Yitzhaky
  and Kopeika), with the dip's `depth` (at or below 0: no dip). Limits: one
  straight, even motion of the whole frame on detail in every direction; a
  scene's own one-way edges read as motion along them, a repeating pattern puts
  its period in the length, and under 2 px cannot be told from none. A flat
  picture has no estimate.
- **`LookAlike`** → `LookAlikeReport { hash: [u32; 2] }`: the picture averaged
  by area to 32 × 32, each mean rounded to 2⁻²⁴, their mean taken away, the
  8 × 8 lowest frequencies of the DCT-II, bit `u + 8·v` set where a
  coefficient is above the median of the 64. `LookAlikeReport::distance` is the
  Hamming distance, `0..=64`. A flat picture is all zeros.

### Multi-still and print nodes (`nodes/multi/`, `nodes/print/`)

Inputs are the graph's linear PixlRGB `f32` images (`FocusStack` therefore compares linear luma and
copies `f32`, not the file's codes). The maths is the `multi`/`print` modules' kernels (`align_luma`, `merge_linear`, `stack_energy`,
`linear_to_inks`, `ink_stats`), shared, not copied.

| Kind | Ports → output | Payload | Reach | Exact | Replaces |
|---|---|---|---|---|---|
| `AlignTranslation` | reference, moving → Measurement(`AlignReport`) | max_shift | Whole | no | `align_translation` |
| `MergeHdr` | frames (variadic) → Image | frames `[HdrExposure { exposure_ev, shift_px }]`, headroom_nits | Whole | yes | `merge_hdr` |
| `FocusStack` | frames (variadic, at least two) → Image | — | Whole | yes | `focus_stack` |
| `FrameUse` | frames (variadic) → Measurement(`FrameUseReport`) | of (`MergeHdr(…)` or `FocusStack({})`, the merge's own payload) | Whole | yes | — |
| `CmykSeparations` | image, spots (variadic Plane) → Plates | profile (`FileSource`), spots `[SpotColour { name, alternate: Cmyk([f32;4]) \| Lab { l, a, b } }]` | Whole | yes | `separations` |
| `PlateTrap` | plates → Plates | width (final px), scale (render px per final px), min_step (density) | Whole | no | — |
| `PlateOverprint` | under, over (Plates), mask (optional Plane) → Plates | meeting (`Knockout`, `Overprint { inks, zero: Clears \| Leaves }`) | Whole | yes | — |
| `PlateProof` | plates → Image | canvas, profile (`FileSource`) | Whole | yes | — |
| `EncodePlates` | plates → Encoded | — | Whole | yes | — |
| `Preflight` | image → Measurement(`PreflightReport`) | profile, total_ink_limit, min_dot, resolution (`NotChecked`, `Check { effective_ppi, ppi_minimum }`) | Whole | no | `preflight` |

`FrameUse` says how much of each frame a merge or a stack of the same frames
and payload uses: its share of all the weight, and the share of pixels where it
weighs most (ties to the earliest; a pixel no frame weighs is no one's, so the
shares can sum below 1). A merge's weights are the triangle weights of the
samples it adds, over the three channels; a stack gives each pixel whole to one
frame, so both shares are that frame's share of the pixels.

`Value::Plates` holds named 8-bit plates at one rectangle (C, M, Y, K, then
spots). A spot is the caller's `SpotColour`: a name and a CMYK or Lab
alternate; **no spot colour library ships**. `PlateTrap` spreads the lighter
ink under the darker: a pixel's neutral density is the sum of coverage times
ink density (C 0.61, M 0.40, Y 0.16, K 1.70; a spot from its Lab `L*` or CMYK),
at most 2.0, and a plate present at `q` spreads into a pixel within the radius
that is darker by more than `min_step` (so black is never spread; equal
densities trap nothing). The radius is `round(width * scale)`, so a proxy
render traps at its own scale; 32 px is the cap. **Overprint:** separate each
object on the whole canvas, then `PlateOverprint` prints its plates over those
below: the inks it names take its values (a zero clears or leaves, PDF's `OPM`),
the others keep what is below; `Knockout` replaces them all. `PlateProof` shows
plates as a picture: the process inks through the profile (perceptual, black
point compensation), each spot then filtering that light by its alternate's
colour (`1 − s + s · spot` per linear channel; a spot's real opacity is not
modelled). `EncodePlates` writes the
bytes below. `CmykSeparations` layout (little endian, no padding): `b"PXPL"`, `width`,
`height`, plate count as `u32`, then each plate `width × height` bytes, row
major (0 no ink, 255 full), in the order C, M, Y, K, then the spots in port
order. An alpha picture is refused by `image`.

### Subgraph and proxy follow-ups

A `Subgraph`'s inner render takes the outer call's `CancelToken`
(`Cancel::token`); the inner steps add to the token's progress counters. The
no-implicit-state sweep of `nodes/planes`, `nodes/document`, `subgraph*.rs`
and `lower/{masks,styles,document}.rs`: `Generator::reads` and `Shaper::reach_px`
return `ReadReach { Nothing, Within, Whole }` (no `Option` or `usize::MAX`),
`PathArrowhead` states `ends: ArrowEnds` (not two booleans), a held subgraph
input is `HeldValue::{Unevaluated, Known}`, and `_ =>` arms over this crate's
enums are named.

## Text (`nodes/text/`, S8; [text.md](text.md))

Text is shaped by real fonts the caller supplies (`Resources::fonts`,
`crate::text::FontData::parse`, its format stated), through `Value::Glyphs`. The built-in
single-stroke font and the caller's glyph tables are gone;
`TextOutline` and `TextOnPath` are replaced by the four kinds below. A
document `Text` / `TextOnPath` layer lowers to `TextShape → TextLayout →
GlyphOutlines → VectorFill` and must state `TextFont::Resource { key,
fallback_fonts }`.

| Kind | Ports → out | Payload (short) | Reach | Replaces |
|---|---|---|---|---|
| `TextShape` | → Glyphs | `direction` (`LeftToRight`, `RightToLeft`, `FromText`, `TopToBottom`), `spans`: `text`, `font`, `fallback_fonts`, `size_px`, `features` (tag, value), `variations` (tag, value), `language`, `script`, `letter_spacing`, `word_spacing` | Whole | the 0.62 em advance, the builtin glyph table |
| `TextLayout` | `glyphs`, `path`? → Glyphs | `frame` (`Point`, `Box`, `Chain`, `Path`), `align` (`Start`, `Centre`, `End`, `Justify { last_line, gaps }`), `block_align` (`Start`, `Centre`, `End`), `line_height` (`FromFontMetrics`, `Multiple`, `Pixels`), `paragraph_spacing`, `first_line_indent`, `tabs`, `overflow` (`Refuse`, `Clip`, `Report`) | Whole | `layout_text`, `text_on_path_segments` |
| `TextMetrics` | `glyphs` → Measurement (`TextMetricsReport`) | none | Whole | the 0.62 em hug measure in `layout.rs` |
| `GlyphOutlines` | `glyphs` → Geometry | none | Whole | `TextOutline`, `TextOnPath` |
| `GlyphColourLayers` | `glyphs` → Image | canvas, palette, foreground, resampler | Whole | — (COLR, SVG and bitmap glyphs, see [text.md](text.md)) |
| `GlyphRun` | → Glyphs | `glyphs: [RunGlyph { font, glyph_id, origin, size_px, rotation_radians }]` | Whole | — (PDF text at the file's own positions) |
| `TextAnimatorOpacity` | `path`, `glyphs` → Plane | canvas, range_start, range_end, feather, opacity | Whole | — (per-glyph opacity as a Composite `mask`) |

A glyph's contours are one `Join` component (non-zero winding, the font's own
directions), so counters cut holes in `VectorFill` and `SceneExtrude`.
Importers: [import.md](import.md).

## The GPU executor (`src/gpu/`, S6)

The CPU executor is the oracle: bit-exact, the same at any thread count. A
GPU render is held to a stated tolerance against it. Backends: Metal
(Apple's systems) and Vulkan (Linux, Windows, Android). The graph family's
kernels bind 7 storage buffers a dispatch and the grade family's 8; a scene's
card pass, the one render pipeline, 2. There
is no web build yet, so `GpuBackend::WebGpu` is refused by `gpu.backend`.

**The WebGPU mirror** (`webgpu-mirror`, `src/gpu/mirror.rs`) is a test
instrument, not a backend: it holds the kernels to Chrome's WebGPU (Dawn)
with no wasm build. With `PIXL_WEBGPU_MIRROR` naming
`tools/webgpu/mirror.mjs` and `PIXL_DAWN` the directory of the `webgpu`
npm package (0.6.2), each session starts that program and gives it every
module, buffer, write, dispatch, card pass and copy; every readback is Dawn's, so the parity
suite judges Dawn. The device has no features and WebGPU's default limits
(`PIXL_WEBGPU_LIMITS=max`: the adapter's), and the session refuses what
they cannot bind by the field it always does. The native work still runs,
for the caller's textures, which cross to Dawn as their bytes.

```sh
PIXL_GPU_REQUIRED=1 PIXL_DAWN=/path/to/node_modules/webgpu \
PIXL_WEBGPU_MIRROR=$PWD/tools/webgpu/mirror.mjs \
cargo test --profile ci --features webgpu-mirror --test gpu -- --test-threads=4
```

**Placement** (`render.rs`), one enum, caller-stated, no fallback:
`Cpu`; `Gpu(GpuTarget { session, device_outputs, fast })`; `PerNode { gpu,
cpu_nodes: Vec<Uid> }`. It governs nodes whose output is an Image or a
Plane, and `EncodeFrame`; every other value is made on the CPU. Under a GPU placement a node
with no kernel is refused by `nodes[<uid>]` ("Kind has no GPU kernel
(why); name it in Placement::PerNode's cpu_nodes, or render on
Placement::Cpu": `kernels::refusal`, the one text). An unknown uid in
`cpu_nodes` is refused by `placement.cpu_nodes[i]`.

**Fast paths** (`FastPath`, `GpuTarget::fast`): quicker ways to nearly the same
picture, for a view while it moves. None is taken unless the caller states it,
and the graph stays as it is, so the same graph exports exactly. A node that took
one ends its report's line with it, and its key, so that of everything after it,
is another than the exact picture's. The CPU has none. `CheckLate` is the one
whose picture is exactly the exact path's: it gives up when a bad sample is
heard of, not a bit of any sample, and shares the exact picture's keys.

| Path | Node | What is given up | Held to |
|---|---|---|---|
| `CheckLate` | the render | No sample. The refusal of a bad one comes after the render has returned ("Checked late", below) | `a_late_check_changes_no_bit_and_two_are_out_at_most`, `a_late_checks_bad_sample_is_refused` (tests/gpu.rs) |
| `ShadeOnce` | `SceneRender` | A triangle is shaded once a pixel, at the middle of the samples that see it; coverage is the exact path's ([scene.md](scene.md)) | `the_scenes_fast_paths_are_nearly_ours` (tests/gpu.rs): a mean under 0.01, fewer than 1 pixel in 10 away by more than 1/32; a flat unlit scene is the exact one |
| `MipTextures` | `SceneRender` | Textures read trilinearly from halved levels, not by the exact footprint's weights ([scene.md](scene.md)) | the same test |
| `ReducedStills` | `DecodeFile` | A JPEG shown under half its size (the render's `scale`) is decoded at 1/2, 1/4 or 1/8 by its reduced inverse DCT, the least still no smaller than shown, and resized from there; stated on a GPU placement, the decode itself the CPU's (`cpu_nodes`). Not one with a gain map, a lossless one, one with its own `DecodeScale`, nor a `Still`, which holds no file | `a_reduced_still_is_nearly_the_exact_one` (tests/gpu.rs): on a photograph at 1/4, a mean under 0.02; at half size or over, the exact picture |
| `HardwareEdges` | `SceneRender` | The card decides what an opaque triangle covers and hides: corners on a grid of 1/256 pixel, its own depth. The light is the exact path's | `the_hardwares_edges_are_nearly_ours` (tests/gpu.rs): fewer than 1 pixel in 1,000 away from the exact picture by more than 1/64 |

**A page that stays smooth however much is on it** needs no path of its own. Leave
the sharp picture on the device (`device_outputs`), `pin` it on a `Solid` of its size,
and while the hand moves render that `Solid` under a `Transform3` and a `Place`: one
resampling, whatever the page holds, soft only by as much as it is enlarged. Draw the
page itself when the hand stops, or whenever a frame has time to spare. What the
picture does not cover comes in clear, so draw it a margin larger than the view.
`pdf_view` and `svg_view` in `examples/sessions.rs` time both ways.

**Resident values** (`exec.rs`). One storage buffer of f32 per value
(buffers, not textures: WebGPU has no f32 RGB texture and RGBA16F would
round): an image's colour, `channels` a pixel, then its alpha plane when
it has one; a plane's samples. Bits are kept on the way in and out. In a
render each finished value is a `Slot`: `Host(Value)`, `Device(Resident)`
or `Both` (after one transfer, never repeated). The executor moves an
input to where its consumer runs, and reports each move in
`RenderReport::transfers` (`Transfer { uid, direction: Upload|Readback,
bytes }`). The cache stores slots, so a value stays on the device across
renders; `NodeKey` gains the device (0 the CPU, else `GpuSession::id`).
Outputs named in `device_outputs` stay there as `Pixels::Gpu` images
(colour at offset 0, alpha after it, one buffer); others are read back.
A plane output is always read back (`PlaneValue` holds CPU samples).

**Frames.** `Resources::gpu_frames` holds the caller's `GpuFrame`s
(uploaded once, reused); a `GpuFrameRead { key, colour }` node reads one
on its own session through the `frame_ingest` kernel (f16 or f32, RGB or
RGBA, into colour plus an alpha plane). On the CPU it is refused.
A host's decoded video frame comes in through `FrameSourceRead`, which
unpacks it on the device (see the table below). The frame is one binding, so
past the device's largest (128 MiB under WebGPU's default limits) it is
refused by `placement`.
Platform textures come in through `GpuTexture` ("A platform's textures",
below); an Android hardware buffer is not taken.

**OpSpecs** (`spec.rs`), one per kernel, as data: name, `Template`, WGSL
body (`ops/*.wgsl`), field list and `ParityClass`. The field list drives both the WGSL accessors
(`<spec>_<field>()`, generated) and the Rust `Pack`. A pack fills its
fields by name, in order, and `done()` is `Invariant` on a mismatch, so a
word's offset is written once. Templates (`tpl_*.wgsl`): Pointwise
(`body(i, x, y)`), Composite (the 27 blend formulas as one switch,
source-over with separate alpha, an optional mask, an analytic space move
in and out), Separable (`pass_x`/`pass_y` with `weight`, `norm`,
`finish`), Reduce (a run of elements a thread, `atomicMin` where one is found), Gather
(an inverse map per output pixel, `map(x, y, c)` and `post_alpha`; the
template's own fields, packed before a spec's, name the `Sampler`:
`Kernel` is `warp::PointSampler` with its widening under minification
(an unstretched point keeps six weights an axis, a stretched one 48; a
point whose every tap is clear writes zeros without any),
`BilinearClamp` effects' straight bilinear, `BilinearTransparent`
CornerPin's, `BilinearZero` PlaneOffset's), Resize (`fast_image_resize`'s
two-pass convolution, alpha premultiplied), Stamps (a run of layers laid
on one picture, "Batching" below), Mosaic (a RAW develop's
kernels: `kernel(i)`, with the filter array, the area and the white
balance as the template's fields). A step states its thread count
(`Threads::Destination` or `Count(n)`). The grade family
(`Template::Grade`: SpaceMove, Primary, Tone, HslBands, the pointwise ops
of wave 2, the guard, Dehaze and the local Laplacian) is one module
working in place on RGB. The compensated class (`opaque()`, item 83) is the master's
guard's, inside that module. A node's packer (`kernels.rs`) turns its
payload into a `GpuWork { output layout, uploads, work buffers, scratch,
steps, count }` (`count`: words the node's kernels count into, and the
report's line they make once read back),
and its line in `node_kinds!` names the packer: `Kind(Payload) =>
crate::gpu::kernels::packer`. A line with no packer is `GpuKernel::None`.
`NodeKind::gpu_coverage()` lists them.

**Checks.** The float check runs on the device: the `check` reduce writes the
first sample that is not a number (or an alpha or coverage sample outside
`0..=1`) into the node's counter. With or without a cache, it runs after a GPU
node whose output is wanted or read back by a CPU node, and after every GPU
node when validation is on. A value a node keeps of its own is checked when
made. A cached device value that was not checked is checked, under the node
that reads it from the cache, before its first reader, in the first render that
reads it; a bad one stays unchecked, so every later reader is refused too. The
counters are read before any readback and at the end. The first bad node in
evaluation order fails the render with `Invariant` naming `nodes[<uid>]`.

**Checked late** (`FastPath::CheckLate`). The exact render waits for the card once,
to read its counters, so the host and the card never work at once. Stated, the
render returns as soon as the work is submitted.

- *When it runs late.* Every output stays on the device (`device_outputs`), and
  the host has read nothing from the card and has nothing to read: no output or
  input of a CPU node read back, no measurement or count that plans or words a
  report, no WebGPU mirror. Else it runs as ever. Each output's line says
  `checked late`, or `not checked late: <why>`.
- *Where a bad sample is refused*, with the exact path's `Invariant` naming the
  node: by the next render on the session that states `CheckLate` and finds the
  check arrived; by `GpuSession::settle()`, which waits for every check out and
  gives the first refusal; and by `GpuPixels::read_back` of the picture, every
  time. A render or `settle` gives a refusal once. A caller who ends on a late
  render calls `settle`.
- *At most two renders' checks are out*: a third waits for the oldest. A
  cancelled or failed render leaves none.
- *The cache is given nothing* a late render made until its check has been read
  and passed, by the next render that finds it so; a bad one's is dropped. A
  render that did not state `CheckLate` is so never handed an unchecked value.
- *Not waited for:* `GpuTexture::write` of an unchecked picture shows it as it
  is; and a picture the host itself hands back to the engine (a pin) carries no
  check with it.
- A lost device is the next wait's refusal, as ever.

**Parity** (`parity.rs`): `parity(request, gpu_placement)` renders on
`Cpu` and on the GPU and compares every raster output: absolute error at
or below 1.0, relative above. The budget is the loosest `ParityClass` of
the nodes the GPU ran (`NodeReport::parity`). `TOLERANCES` is the one
table: Exact (0); Pointwise and Spatial (8-bit ≤ 1 code on ≤ 0.1% of
samples, 16-bit ≤ 4 codes, F32 ≤ 1e-4, mean ≤ 1e-5); Warp (8-bit ≤ 1 code
on ≤ 1%, 16-bit ≤ 8, F32 ≤ 1e-3); Transcendental (the master's f32 ICtCp
hold, whose PQ inverse EOTF raises a relative error to an exponent near 79:
F32 ≤ 5e-4, mean ≤ 5e-4); Vote (a demosaic's choice between candidates,
which may flip where two all but tie, so its bar is the mean: F32 ≤ 5e-6,
largest ≤ 0.1; measured over three cameras' whole files at 5e-7 and 0.023).

**Buffers** (`device::Pool`). A buffer's room is its length rounded up to a
size class (from 64 words, quarter steps of a power of two, never past what
the device binds); `GpuBuffer::floats` stays the length asked, and a cache
charges the room. A render keeps a free list by class: a buffer goes back to
it when its last holder drops it, and work recorded later uses it again (one
queue, in order). The list ends with the render; what is free then, and a
buffer that outlives it, go to the session, which keeps 256 MiB of them. An upload does not submit:
the queue's writes run before the work submitted next, so an upload or a
cleared buffer takes only one the queued work does not name, and a write to
one it does name submits first. Past 64 MiB of writes since the last submit,
the recording is submitted; a longer write goes in parts of that size, so the
queue's staging stays bounded.

**Uploads.** An upload's words are data with an owner (`kernels::Words`): a
packer's own, or a caller's as they stand (a decoder's bytes, a host picture
or plane). The host copies none of the second kind: the queue's one copy into
its staging memory (`write_buffer`, on the render's thread) is the only one.
Bytes go as they lie, little-endian, a tail short of a word padded with zeros.
`FrameSourceRead`, `PixelSource`, `Still` and `RasterImage` unpack on the
device (`frame_unpack`); `MemoryFrameRead` is the host's, and what reaches the
device is its working-space `f32` picture.

**A source's samples.** Placed on the device, `PixelSource`, `Still` and
`RasterImage` upload their samples once, as stored (8- or 16-bit integers,
half or `f32`), and the cache keeps them under the node's key at its own size
and the session, with what reads them. Where the picture itself is not kept
(no room to keep it whole), another scale or rectangle decodes no file and
uploads nothing: the kernel reads the kept samples, and a proxy's resize
follows on the device. A node named in `cpu_nodes` is made on the CPU as
before. One with no kernel is refused like any other: samples or a file in an
ICC profile, a colour whose move is Little CMS's, an applied gain map, and a
source larger than one binding. The one profile read on the device is an 8-bit
`Still`'s whose way in is a table a channel and a matrix (sRGB, Display P3,
Adobe RGB, a grey curve): its codes go up as the caller holds them and
`frame_unpack` reads each through the CPU's own 256-entry table, then the
matrix (`cms::Codes`). A grey pixel is a function of its one code, which the
table holds whole.

**A profile's tables** (either device) are built and held against Little CMS's
own transform once for a profile, a channel count and a depth while the render
cache holds them; with no cache, once a render.

**Batching.** A render is one recording (`device::Recorder`), submitted
when something must come back (a wanted output, a CPU node's input, a
measurement that plans what follows: a Dehaze light, a local Laplacian's
range), when too much is queued or written, or when what is queued is a part.
Report counts and the check's counters come back with whatever is read next,
never on their own.
- *In parts, so a frame stops when told.* Each queued pass is measured: its
  workgroups times their size, times the records a thread runs (a chain's, the
  mean entries of a run's tiles; a card pass counts its target's pixels). Past
  `PART_WORK` (about 2 ms of an RTX 5060) the recording is handed over, never
  inside an open chain or run, so a pass is never cut and one larger than a
  part goes as one. At most two parts are unfinished on the device: before a
  third submission the oldest is waited for, then the render's `CancelToken` is
  read, as it is before every submission; a cancelled render is `Cancelled`
  (stage `gpu`), submits nothing more and gives the cache nothing it did not
  finish. A wait that fails (a lost device) is an error. On the web no wait
  blocks. A frame under one part is one submit; no sample depends on where the
  parts fall.
- *One pass for the edits of several nodes.* A grade whose input nothing
  else reads (one consumer, not an output, not held by the caller's cache)
  is made on that input's own buffer. Its pointwise kernels are functions
  of one pixel, and neighbouring ones are run by the generated `chain`
  entry: one dispatch, a record an op, whichever node each came from. A
  kernel that reads its neighbours ends the chain. Records that use the
  scratch share a pass where each meets only its own pixel's element of
  the planes it names, and what one writes no other thread of the pass
  reads or writes (`Touch`): a plane at the same offset, or a picture's
  pixels or more apart.
- *One dispatch for a run of layers.* A `Composite` on a picture, both on the
  device, is a record of the `stamps` kernel: its `over` read at the pixel as it
  lies, or, for a `Place` only that composite reads, sampled as it is laid (a
  *stamp*, where validation is off: the `Place` is not made by itself and its
  report says "drawn with its reader"); its mask read at the same pixel; its
  own opacity, blend mode and space. Composites on one picture, one after
  another, are one dispatch, whatever they lay: the records are binned by
  32-pixel tiles, order kept, and each pixel's running colour stays in a
  register from layer to layer. The taps and the source-over are `Place`'s and
  `Composite`'s own, so the bits are theirs. A `Sprites` node's sprites are
  records of the same kernel, each from its picture; a part is the taps' box,
  and outside it reads clear. A run reads at most six pictures
  and planes (`STAMP_SOURCES`: with its words and the picture it draws on,
  WebGPU's eight storage buffers a stage), one read by several layers counted
  once; a seventh begins another run. Packing sources into one buffer by a copy
  is not done: the copy reads and writes a whole source, which is what the pass
  it would save reads and writes of the picture.
  - A layer's box, then its mask, are tested before its picture is read.
  - A layer that is Normal at opacity 1 with no mask and an `over` with no
    alpha plane replaces what lies under it (`source_over` gives `cs` itself
    at 1, over anything), so a tile it covers whole starts at it. A placed
    picture never does: its alpha is a sum of weights that need not come to 1.
  - Where `under` is not the picture drawn on, the run starts from it (slot
    0) and lays every tile, in place of a copy before it.
  - *A flat ground is not made.* A `Solid` of alpha 1 under a `Composite`,
    `Sprites` or `Boxes`, over all that node is made on, read by nothing else
    (no output, no pin, not kept whole by the cache) and with validation off:
    the run, and `Boxes`' dispatch, start from its colour, stated in the
    dispatch's header with no buffer bound (`spec::RUN_GROUND`), and lay every
    tile. Neither the `solid` pass nor a read of it happens; its report says
    "drawn with its reader". Where the reader lays nothing, the colour is
    filled into its picture. The samples are those of the ground made apart.
    A `SceneRender` on such a ground under a plain composite lays itself
    ([scene.md](scene.md)).
  - A dispatch that neither binds the run's picture nor writes one it reads (a
    mask made between two layers) is queued ahead of it and does not end it.
    Any other dispatch, a write of a buffer it draws or reads, a readback or a
    submit does.
  - With a cache only a layer that moved is stamped: a `Place` whose still key
    ("The picture under a change.") the render before also asked for is made,
    and kept.
  - A step with nothing to do on the picture it lies on, of its very shape (a
    `Crop` to the whole picture, a layer wholly off it), is that picture: no
    copy.
- *One dispatch for a run of paths.* A `VectorFill` or `VectorStroke` of a
  solid or a ramp (a glyph outline filled is one), or a gradient over the canvas
  (`RampFill`, `LinearGradientFill`, `RadialGradientFill`), that one
  `Composite` alone lays as `over` on a picture, is not made by itself either,
  whether or not the render before asked for it: its report says "drawn with
  its reader". Nor is a group of them (plain composites with no mask, one of
  them on another, as a layer's fill and stroke are), nor a mask that is paths'
  coverage alone: a fill's or stroke's `AlphaToPlane`, the same through a plain
  composite over a clear solid, and such planes intersected (nested clips). A
  group holds 8 paints and a mask multiplies 8 clips at most. A clip's plane is
  still made for a reader that needs the picture of it (an image, a soft mask
  met with it); the paths beside it draw from the words all the same.
  Composites that draw paths onto one picture, one after another, whatever
  their paths, paints, blends, opacities and clips, are one dispatch of the
  `paths` kernel, binned and laid as the stamps are. A record is the blend and
  a list of entries, each a path's header or a ramp's: the paints, then the
  clips. The mask is found before any paint's edge is read, no pixel outside a
  clip's picture is visited, and a tile inside a path reads no segment of it
  but for the steps that do not cancel. The lists and stops lie end to end in
  one buffer, a path there once however often it is drawn, and a run ends
  where its words or that buffer would pass a binding. The coverage and paint
  (`ops/vector_parts.wgsl`, `ops/ramp_parts.wgsl`) and the source-over are
  `vector`'s, `ramp`'s and `composite`'s own: paths and their clips are the
  very bits of those made alone, ramps and groups within a rounding (a driver
  may fuse a product and a sum in one shader and not in another). A
  pattern, a soft mask or any other made plane as a mask, a group with an
  opacity or a blend of its own, a picture read twice and a picture that is no
  path's are made as before.
  With a cache a path's words (its tile lists and its paint) are kept under its
  key, so one that stands still is only laid.
- *The words stay on the card.* With a cache, each session keeps one buffer of
  paths' words in it (a shelf): a path's words are written there once and
  found again by their address, so a frame uploads only the words that are
  new (`transfers` counts those alone) and its runs bind the shelf. Places are
  only appended, so a write never lands under work that reads it and forces no
  submit. Where a step's words do not fit, a shelf of twice the size (at most
  64 MiB, a binding and the cache's budget) starts empty, and the run ends
  there; the old one goes once no recorded work names it. Its bytes are
  charged to the cache, which may drop it. Without a cache, and for words past
  the largest shelf, a run uploads its own table.
- *Coverage is not kept.* Each frame works a path's coverage out from its
  words, text's letters included. A `roi` that scrolls leaves the geometry where
  it is, so its words are found again. A copy of coverage for geometry that
  moved, by whole pixels too, would not be the same bits: the kernel works in
  f32 canvas coordinates, where the rounding of a segment's crossing follows the
  coordinate's size.
- *Only what is needed.* Cache keys are looked up before the plan runs and
  the need is walked back from the outputs: a node nothing needs is neither
  run nor reported. A picture made in the middle of a pass is not cached;
  its key misses next time and the chain is run from the last value held.
- A cache hit reports `parity: Exact` whatever device made it; `parity()`
  renders its GPU side uncached, so no budget reads that field.

Measured 2026-12-22 on the RTX 5060 over Vulkan (`--profile ci`), a RAW
developed whole with edits on three nodes, decode and readback included,
against the CPU at 8 threads: Canon R5 (17 MP) 285 ms against 2161 (AHD 306
against 2934), Nikon Df (16 MP) 335 against 2084, Sony A7R IV (60 MP) 777
against 6923. The decode is 125 to 220 ms of each
(`camera_files_hold_parity_and_are_timed`, by hand).

**RAW** (`raw.rs`). `RawDevelop`'s Scene mode is decided by
`raw_scene::decide`, the CPU's own, and its steps are `raw::bands`' and
`demosaic`'s transcribed over the whole area: the stored samples go up as
they are, and nothing comes back but three counts. Markesteijn runs the
CPU's own 512-photosite tiles; a region demosaics only what it covers.
- *A learned demosaic* (`SceneDemosaic::Model`) runs on the provider its
  `ModelRef` states, with the mosaic steps before it on the CPU; its camera
  RGB is uploaded and the finish runs here. So a pixl-demosaic develop
  costs one upload of the picture, and the edits after it stay on the
  device.
- *Refused* (`GpuKernel::None` with the reason): `Clamped` mode, the
  wavelet `denoise`, a stated colour other than linear PixlRGB, a filter
  tile past 48 photosites.
- The report's line is the CPU's. For a region, the changes counted after
  the demosaic (Clip, Blend, Diffused) are the region's own pixels'.

**Coverage** (counted in `node_kinds!` on 2026-12-23): 177 kinds. 110 make a
picture, a plane or a mosaic; 93 of those have a packer. The other 17 are
sources, models, serial algorithms, `PlateProof` and `Subgraph`, each with its
reason below. The kernels of 2026-12-23 (live strokes, moving transitions,
`FlowFrames`, `TileImage`, `EncodedLumaToPlane`, shadows, material maps,
environments, `DeepFlatten`, COLR v1) are written, not compiled, and no parity
case of theirs has run.

| Kind | Kernel | Class |
|---|---|---|
| Solid | `solid` | Exact |
| Crop, Retime, TimeRemap, Switch | `cut` | Exact |
| LayerMix | `layer_mix` (as `GradeOps`' layers; grey is `None`) | Pointwise |
| Composite | `composite` (27 modes; working space or an analytic encoded space; an HDR or tone-domain blend space is `None`) | Pointwise |
| Sequence | `solid` + `composite` in place per clip and dip; a clip that slides, is wiped or zooms goes through `cut`, `wipe` or `place` first | Pointwise; Warp with a wipe or a zoom |
| FrameBlend, ShutterIntegrate | `weighted_sum` (accumulate, divide) | Pointwise |
| RampFill | `ramp` | Spatial |
| PlaneCombine, PlaneInvert, PlaneOpacity, PlaneContrast, PlaneCurve | `plane_algebra` | Pointwise |
| SetAlpha | `set_alpha` | Exact |
| Mix | `backdrop_mix` | Pointwise |
| AlphaToPlane, LumaToPlane, EncodedLumaToPlane | `to_plane` (the last moves the light into sRGB first) | Pointwise |
| TileImage | `tile_image` (each pixel gathers the copies that reach it, in the CPU's order; over 1024 of them at one pixel it is refused) | Warp |
| MaskLinearGradient, MaskBidirectionalGradient, MaskRadialGradient, MaskEllipse | `mask_gradient` | Pointwise |
| MaskRect, MaskPolygon | `polygon` (`rasterise_pixels` per pixel: 16 sub-scanlines, the winding at the pixel's edge, its crossings in order, `add_span`'s formulas; refused when edges × (1 + the most one line crosses) passes 2²²) | Spatial |
| VectorFill, VectorStroke, PaintFill, LinearGradientFill, RadialGradientFill | `vector` (the document rasteriser in f32; a path as the per-tile lists the CPU reads, see "Vector paths by tile"; a stroke's dashes cut and widths by arc length; a pattern's texel rows and columns from the CPU's own function; a coverage-driven fill always carries an alpha plane, where the CPU drops one that is all 1) | Spatial |
| PlaneBlur | `gaussian` (separable) | Spatial |
| SvgFilter | `svg_filter`, a dispatch a primitive on the region's premultiplied RGBA (a blur of both axes two; an input in another space moved first), buffers used again after their last reader. Blends are `blend.wgsl`'s formulas. `feMorphology`, `feTile`, `feImage`, `feDisplacementMap`, `feConvolveMatrix`, `feTurbulence` and lighting are `None` | Spatial |
| PlaneFeather | `feather` (3× box each way in the CPU's fixed point, by running sums: down, a thread to a run of `max(2r + 1, 64)` samples of a column; across, a group to a run of a row, `2r + 1` rounded up to a multiple of 256, summed 256 samples at a time by prefix in workgroup memory, so its threads read neighbours and not 256 rows) | Exact |
| Place (identity: `cut`), Liquify, WarpGrid, Framing (its orientation, and a crop alone: `turn`) | `place`, `liquify`, `warp_grid`, `framing` on Gather, sampler `Kernel` | Warp |
| Retouch | clone, red eye and pet eye: `retouch` over the step's own pixels (their coverage from the CPU's rasteriser), laid back by `lay`. Heal, Patch, Move, Fill, Remove and any step with a refine are the CPU's own code over what the step reads, on the caller's threads (`Step::Host`: those pixels read back, the changed ones uploaded, one wait a step): a membrane solved in f64 and a patch search a rounding would send elsewhere | Pointwise; Exact for a host step |
| LensCorrection | `lens_gain` on the source (the flat field in its planes, a source vignetting, into the planes red and blue are placed apart in), `lens` on Gather, sampler `Kernel` (every map's displacement worked out by itself, never as the difference of two canvas points), `lens_gain` on the frame (back, its vignetting). A device image carries its `planes` and `primaries` (`Basis`) as the CPU's does | Warp; Pointwise with gains alone |
| MeshWarp, Displacement | `mesh_warp`, `displacement`, sampler `BilinearClamp` | Warp |
| CornerPin, PlaneOffset | `corner_pin` (`BilinearTransparent`), `plane_offset` (`BilinearZero`) | Warp |
| Resample | Resize (Nearest, Bilinear, CatmullRom, Lanczos3; `Ai` is `None`) | Warp |
| Sprites | a `stamps` record a sprite, after a clear where there is no `under` | Warp; Pointwise for a picture read at the pixel |
| GradeProbe | GradeOps' runner as far as the plane: a group's mask cut out, or the qualifier's key written into the picture and cut | as GradeOps |
| GradeOps, Adjustment | the grade family, every op. `plan.rs` plans a stage's ops one after another as pixel and grid kernels: the pointwise ops (`grade.wgsl`, `lut.wgsl`, `effects.wgsl`), the ops that read past a pixel, Qualifier, Denoise and the ICtCp bands (`spatial.rs`, `spatial.wgsl`; GaussianBlur and HighPass take the picture's three channels in one pass a direction), Dehaze and the local Laplacian (their own files; Dehaze's box means, which the tone ops, the Qualifier, the glows, local contrast and smoothing share, are exact 96-bit sums, along rows by `box_rows`, a group to a run summed by prefix as PlaneFeather's are, then down columns by `box_runs`, a thread to a run, with the guided filter's four planes, then two, in one dispatch a direction; the patch minimum's threads lie along rows in both directions), adjustment smoothing (`smoothing.wgsl`: the op's change through the same guided filter on frame-anchored cells). A stage may stand in any space PIXL defines, log and PQ/HLG among them (`move_through`); a caller's ICC profile goes through Little CMS and is refused. Denoise's noise, when not held, is measured by the device as far as order statistics: for each 32 px tile (the whole rectangle when none counts) the key's exact mean and each band's median |d| (the exact sample, found a byte at a time from its bits by counting), and only those are read back, for the CPU's code to choose the bins and flat tiles from. Dehaze's light, when not held, is chosen by the CPU's code from a list the device makes: the dark channel and its patch minimum (exact minima by order key, one zero), a histogram of the keys' top 16 bits, and every pixel at or above the cut's bucket (four times what the light takes, at least 65,536 entries), which is all that is read back; where more reach the cut (a flat sky) the picture is read instead, a second wait, and the line says so. Both measurements are kept and given back by the plan, as on the CPU ("What a grade measures is measured once", above). With a render cache a `GradeOps` also keeps its picture before the op that changed since the last render (where the ops before it read past their pixel), under the input and what is done to it before that op, and starts there the next time (`Cuts`, its report: "the cache kept"). Not where an op before it pauses for a measurement (a local Laplacian base, an unkept light or noise) or counts for its line (a Qualifier, Defringe, smoothing, PerceptualHsl, Density, a counted Lut or Vignette). A masked group and a layer's own mask are the mask's nodes inlined, each by its own packer (`grading.rs`), and a `layer_mix` through the plane in the stage's space, or in the blend's; a group's ops run on the part of the picture its mask can mark ([grading.md](grading.md)). A count a line states is made on the device and read back for it. A grey image and a wand's mask are refused by their field | Pointwise; Spatial with a neighbour read; Transcendental with an ICtCp op |
| MasterGuard | `guard.wgsl`'s mark on `before`, then its step on a copy of `image`; the pulls read once for the line. Grey is `None` | Pointwise |
| ToneMap, Expand, PeakLimit, DisplayToneMap, GamutCompression, MasterLook | grade-family programs (`master.wgsl`: hdr.rs's curves and limit, the master's hold and gamut compression along the ICtCp path, the final guard on `guard.wgsl`'s words, PIXL's look table and tone, a DCP's tone curve) on a copy of the input, then cut; the counters read once for the line. Grey is `None` | Pointwise |
| HeadroomCeiling | as above; a measured peak is a histogram counted on the device, its percentile taken by `master::nearest_rank` (shared with the CPU). A measured peak under `Ceiling::Peak` is `None` (the output's headroom is unknown before the measure) | Pointwise |
| InspectPlane | the headroom plane (`headroom_plane`, graph pointwise). The gamut warning is `None` (Little CMS) | Pointwise |
| MaskFromPlane | `plane_algebra` | Pointwise |
| PlaneSmooth | `feather`, then `plane_algebra`'s last step | Pointwise |
| PlaneGrow | `extreme` (a sliding extreme widened by doubling, each axis) | Exact |
| PlaneShift | `disc` (a disc's rows read from a table of maxima over 2^level samples, a level at a time, so the cost is the radius, not its square) | Pointwise |
| PlaneStrokeBand | `band` (the chamfer is the exact Manhattan distance, which is separable: relaxed by doubling strides) | Pointwise |
| PlaneBevel | `bevel` | Spatial |
| Channels, PlaneImage | `grey` | Exact |
| ChromaKey, Keyer | `keyer` (the key, then the stack's cleanup, light wrap and grain; the grain's 64-bit hash in word pairs) | Spatial |
| TemporalDenoise | `temporal_denoise` | Pointwise |
| MergeHdr | `merge_hdr` (a frame at a time into weighted sums) | Spatial |
| FocusStack | `focus_stack` (a frame at a time against the best so far) | Vote |
| Glow | `blur_image` each way, then `glow` | Spatial |
| FractalNoise | `fractal_noise` (cells and fades made in f64 by the CPU's own function and uploaded a column and a row) | Spatial |
| Glitch | `glitch` (its rows decided by the CPU's own function) | Exact |
| LightRays, LensFlare | `light_rays`, `lens_flare` | Spatial, Pointwise |
| MaskRange | `keyed` (the picture moved into the key's space, `key_weight`) | Pointwise |
| MaskEdges | `keyed`'s luma, `blur_image` each way, `edge` | Spatial |
| MaskStrokes | `strokes` on the strokes' table (`StrokePlan::table`: segments binned into 64-pixel tiles, a start as whole pixels and a fraction) | Spatial |
| MaskRaster, MaskDepthRange | the CPU's plan reads, keys and resamples the file; the coverage is uploaded and `cut` | Exact |
| PlaneRefine (Guided, by luma or colour) | `guided` (cell means, covariances summed about the window's mean and solved by LDLᵀ, so f32 holds what the CPU does in f64; averaged, interpolated). EdgeSnap (a flood in order), BilateralSolver and Matting (f64 solves over the frame) run as a host step, bit for bit the CPU's | Spatial |
| MaskStabilise, MaskTransport, FlowFrames | `flow` (block matching split so no dispatch compares more than 2²⁰ pixels a block; the commonest shift on one thread; a frame between two mixed from both along the blocks' motion) | Vote |
| PaintStrokes, PatternPaint, EraseStrokes | `paint` on the strokes' table (a bitmap tip and its grain are read by the CPU and held in it); a pattern's texel rows and columns come from the CPU's own function | Spatial |
| Smudge, Mixer | `paint`: the colour each segment lays down on one thread, then the segments laid on all | Spatial |
| GlyphColourLayers | `glyph_layers`: each glyph's steps (fills, clips, layers, gradients) run at each pixel of the 64-pixel tiles they reach, `fill_coverage` shared with `vector`; a clip or layer nested past 16 is refused. A bitmap or SVG glyph is made and moved into place by the CPU's own code and uploaded. Straight colour under a coverage within rounding of 0 may be the ground's on one device and the layer's on the other | Spatial |
| GpuFrameRead | `frame_ingest` | Exact |
| PixelSource, Still, RasterImage | `frame_unpack` on the samples as stored ("A source's samples" above): range, premultiplication and the move as the CPU node does them; `RasterImage`'s grey three times, with no alpha plane when every alpha is full. An 8-bit `Still` under a matrix or grey profile is read through its tables; any other ICC, a Little CMS move, an applied gain map and a source past one binding are refused | Pointwise |
| FrameSourceRead | `frame_unpack` on the decoder's bytes, uploaded as they stand (no float copy): codes, range, chroma siting, YUV's matrix, fields, alpha, then the move `pipeline::ingest` makes. Every `FrameLayout`; a `Frame::Picture` and a colour stated as an ICC profile are refused (their way in is the CPU's) | Pointwise |
| EncodeFrame | `frame_pack`, a thread a word of the frame: the move out of working light, gamut compression, then layout, range, chroma, matrix, alpha, dither and the one rounding, as `frame::Encoded::write`. Every `FrameLayout`. An HDR signal (its MaxCLL and MaxFALL are measured on the CPU) and one through an ICC profile have none | Pointwise; of 8 and 10 bits a code at most one off, 76 in 1.2 million. For who wants bytes: where the device shares the CPU's memory (Apple's) a picture left as floats comes back sooner, 27 ms of a 4K video frame to 38 on an M2 Pro |
| DeepFlatten | `deep_flatten` on a list of the samples' fragments, then `scene_resolve` | Pointwise |
| SceneRender, SceneDepth | `scene`, one dispatch a lens point, over all of a pixel's coverage samples; for each, the nearest opaque fragment, then the blended ones in front of it nearest first until nothing behind shows, shaded as `shade.rs` does. In a `SceneRender`, opaque draws between the near and far planes are the card's: projected on the device, drawn by a render pipeline into the number of the nearest triangle at each sample, its fragments testing coverage and depth by the kernel's own code ([scene.md](scene.md)). For every other draw the CPU's own code clips, projects, culls and bins the triangles into the 16-pixel tiles; `scene_expand` makes each edge's constant for its tile in double-single, so f32 decides coverage as f64 does. A `SceneRender`'s last dispatch divides by alpha, exposes and counts the peak the stated headroom is held to (refused when the counts are read), and lays the picture on an opaque ground where a composite would ([scene.md](scene.md)). Shadow maps are drawn by the same kernel into the scratch, one dispatch a map, before the picture (held ones are copied there by the encoder); a material's maps and the environments' lie in its table (a picture made on the device is copied there by `scene_texels`, never read back; [scene.md](scene.md)), as do a traced reflection's tree of boxes and triangles, which each fragment's rays walk. A shown environment is read where no solid fragment is. One unlit plane through a pinhole is Place's kernel | Vote; Warp for a placed plane |
| RawDevelop (Scene) | `raw_scale`, `raw_balance`, `raw_opposed`, `raw_diffused`, then `raw_ppg`, `raw_ahd` with `raw_difference` and `raw_median`, `raw_markesteijn` or `raw_cells`, then `raw_finish` | Vote (Spatial with cell means or a learned demosaic) |

**CPU-only by nature** (no raster output, or the work is a codec, a
library, a model or a serial algorithm): BlendRange (its move into the stated
space is the CPU's; no kernel is written), Constant, Math, Matrix4,
Transform3, Camera, SubgraphInput, SourceMetadata,
ImageAnalysis, Measure, MaskMeasure, FrameUse, RawNoise, Preflight; the nine Audio
kinds; the path and text kinds (PathLiteral, VectorNetworkPaths,
PathLiveShape, PathSimplify, PathRoundedCorners, PathOutlineStroke,
PathBoolean, PathOffset, PathArrowhead, PathGroup, TrimPath, MorphPath, PathPoint, PathAlong,
RepeaterTransform, TextShape, TextLayout, TextMetrics, GlyphOutlines,
TextAnimator, TextAnimatorOpacity); the scene values (SceneMesh,
SceneImagePlane, SceneExtrude, SceneLight, SceneEnvironment, SceneMerge,
SceneTransform, SceneShadow); the deep kinds (SceneDeep, DeepFromImage, DeepMerge,
DeepHoldout, DeepLayer, DeepShutter); the simulations (Particles, Cloth, Fluid),
which make scenes; trackers (PlanarTrack, Stabilise, AlignTranslation,
OpticalFlow); sources and sinks (MemoryFrameRead, DecodeFile, RawDecode, RawEmbeddedPreview, JpegReconstruct, MasterCacheSource, MasterCacheSink,
EncodeFile, EncodeGainMapFile, EncodePlates);
models (Enhance, PromptSegment, MosaicDenoise); CmykSeparations (Little
CMS); GlyphRun (glyphs) and PlateTrap and PlateOverprint (ink plates), which make no raster;
PlateProof (its plates are CPU values and its colour is the press's ICC profile,
which goes through Little CMS);
MaskWand (a flood fill); SeamCarve (a serial seam search).

**`Subgraph` has no kernel and needs none.** A device render first makes
every `Subgraph` its inner nodes (`design::on_graph::detach_instance`), so
an isolated group or a nested comp is part of the one pass, and the report
lists the inner nodes under `Uid::derive(subgraph, &inner.to_string())`: the
id `Placement::PerNode` names them by. One named in `cpu_nodes` stays a node
and renders on the CPU; one with curves of its own stays a node too and is
refused. An inner time shift of a `SubgraphInput`, refused on the CPU, is an
ordinary edge once inlined.

**Not written yet** (each `None` with its reason):
- *Colour:* `GradeReport.clamped_samples` is
  `ClampedSamples::NotCounted` on the GPU: the kernels that clamp
  (SelectiveColour, a clamping LUT, Levels, Posterize, CDL, the refine of
  Primary and curves, a clamping blend) do not count yet. No render gives a
  caller this number, on either processor: a graph node keeps a grade's lines,
  not its report.

The "80–90%" estimate is met: 91 of 108 (84%), and `tests/documents/cases.rs`
(every layer kind, comps, a timeline) runs on the device but for the nodes
that read a file.

**Placement** (`gpu/mod.rs`). A graph render states `RenderRequest::placement`
(`Placement::{Cpu, Gpu, PerNode}`), and a GPU node with no kernel is refused
by `nodes[<uid>]`. The nodes plan through `grading.rs`;
`plan_grade_held` (`plan.rs`), the whole guarded program, is built for the unit tests alone. The
Primary, Tone, HslBands and SpaceMove words now come from their specs'
packers. Dehaze and the local Laplacian keep their own word layouts
(`dehaze.rs`, `laplacian.rs`): each is a multi-step program with
readbacks whose words the Rust f32 emulation tests read. `guard_words`
stays (item 83's hard cases).

**Device runs** (`tests/gpu.rs`, 2026-12-15, and again with the
one-recording executor and RawDevelop on 2026-12-22): every kind with a
kernel was rendered on the RTX 5060 over Vulkan against the CPU oracle with
`parity`, and passed its class budget; each node's steps and check still
batch as one compute pass. The run found and fixed two executor bugs: an
unbound source buffer was bound to the read-write scratch (a validation error
in both the graph and grade dispatches), and a node's non-raster inputs (a
geometry) were uploaded instead of being left on the CPU for its packer.
On 2026-12-30 the whole suite, the by-hand camera files and `MasterGuard`
included, passed on Metal too (an M2 Pro, macOS 27.3) and again with
`PIXL_GPU_VALIDATE=1`. That run moved PQ to a form about 1 (`common.wgsl`:
errors 14 to 60 times smaller where it is used) and pinned PPG's choices with
`opaque` (item 83). Vulkan has not run on Windows, nor either on a phone.

**A platform's textures** (`gpu/texture.rs`, F10). `GpuTexture` is a caller's
texture on the session's device, of `GpuTexel` F16 or F32 (RGBA) or Rgba8 or
Bgra8: `from_metal` takes an `id<MTLTexture>` made on
`GpuSession::metal_device()` (a `CVMetalTexture` or one over an `IOSurface`
included), `from_dma_buf` a one-plane DMA-BUF on Linux, `from_d3d11` a legacy
shared handle on Windows. All three are `unsafe`: the engine can check a Metal
texture's device, size and format, and nothing of the other two. A session on
the host's own `wgpu` device takes its `wgpu::Texture` with `of_wgpu` (usage
`COPY_DST`).

- `frame()` makes a `GpuFrame` for a `GpuFrameRead` (floats only); `write(&image)`
  puts a render's output into the texture, linear PixlRGB with straight alpha
  (floats only). **One copy each way, on the device**: the
  kernels read and write buffers. Nothing passes through the CPU when the image
  was left on the device (`GpuTarget::device_outputs`).
- A native texture's calls wait for the device, so on return it is the
  caller's again, in the layout it came in (Vulkan's `GENERAL`). A texture of
  the host's own `wgpu` device is not waited for: `frame`, `write` and
  `write_at` submit on the device's one queue, which runs the copy before
  whatever the host submits next. **What bounds the work in flight:** a session
  leaves at most two such copies unfinished, across calls and threads; the next
  waits for the oldest, and so for the render work submitted before it. A lost
  device or a failure on the card is then reported by a later call. The
  caller's own work on a native texture must be finished before each call: no
  fence, semaphore or shared event is taken. A render still waits at its end
  for the checks of its outputs, `device_outputs` too.
- `write_at(&image, origin, &TextureSignal)` writes the picture at its own
  rectangle's place in a texture whose texel (0, 0) shows canvas pixel `origin`
  (`[0, 0]`: the canvas's corner; another, a scrolled view) and leaves the rest
  of the texture as it was. `Working` is `write`'s samples;
  `Display { signal, dither }` is the
  display's picture: `EncodeFrame`'s signals (`f16` extended linear among them),
  alpha premultiplied after the coding. PQ, HLG and profile moves through Little
  CMS are refused by `signal`. One rounding, to the texture's sample.
- Not taken: 10-bit formats, YUV planes, texture arrays, NT handles and
  Android's `AHardwareBuffer` (wgpu has no import for it).

**The host's device** (`gpu/host.rs`). `GpuSession::on_device(&device, &queue)`
is a session on a `wgpu` device and queue the host owns (Metal or Vulkan, with
at least WebGPU's default limits; what is missing is refused by
`device.limits.<name>`). `on_metal` takes an `id<MTLDevice>` and
`id<MTLCommandQueue>`, `on_vulkan` a `VulkanDevice`: both `unsafe`, and what the
host promises is on each. PIXL sets the device's lost callback and uncaptured
error handler only on a device it makes: on a host's it pushes error scopes
round its own work and pops them, and reports a lost device by asking it. The
host submits nothing to the queue from another thread while a render runs where
its API demands that (`VkQueue`), and PIXL's wait for its work waits for the
host's too. `examples/window.rs` draws on a handed device.

**A scrolled view** (`plan/moved.rs`). With a cache, a render of one picture
left on the device starts from the last view of it: the same node at the same
still key (its key but for rectangles: so the same graph, scale, time where it
varies, and session). Where the asked rectangle B has at least half its pixels
in the last one, A, what both show is copied on the device and only what B shows
beside it is rendered, each strip as a region of its own: one strip, or two for a
diagonal move, none where B lies in A. The bits are those of B rendered whole,
by the region contract, so only where every node under the output is exact
(`Op::exact`), none is pinned and no fast path is taken; and only for a single
output. The node's report says "moved: N rows made" (or columns, or both). The
NaN and infinity check covers the strips: what was copied had passed it. Each
view is a buffer of its own, so a picture handed out is never written again. The
cache holds one view a node, and a new view of the same picture drops the last
one's. Each strip waits for the card as a render does, and plans the graph once
more. The CPU renders a scrolled view whole, as ever.

**An edited view** starts from the last view too, where the still key differs:
the same asked rectangle, scale, time, span and session, and the two renders
different in at most half of it. The picture is copied on the device and the one
rectangle outside which both are the same is rendered as a region and laid over
it: the same bits as the whole. The report says "the last view but for WxH at
x,y" (1x1 where nothing shows differently). The rectangle is `changed_rect`'s
comparison, made from what the cache kept of the last render's plan, which is
not planned again. A plan of more than 256 nodes (`EDIT_NODES`) is not kept and
its edits are drawn whole: each changed node is bisected once for every reader
above it, and a long chain would cost the host as much as it saves. Where nothing but
the cache has the last view, the rectangle is drawn into its own buffer and nothing
is copied; a picture the host still holds is never written. So the cache lets the
last view go, and an undo is drawn as one more edit. A scroll and
an edit in one frame are drawn whole. An edited frame keeps no picture under the
changed layer.

**Only what changed** (`plan/changed.rs`). `changed_rect(&before, &after)` is
the rectangle outside which every output shows what it showed: both requests
are planned, a node is the same where its payload, what it names and what it
reads are, a difference is carried forward through each node's `reaches`, and a
changed node marks no more than `Op::ink` says. A layer put on or taken off a
composite is where it marks, and so is a change of its opacity. `Boxes`,
`Shapes` and `Sprites` say where two payloads differ (`Op::differs`): of lists
of one length, what the unequal items mark in both; of lists of two, what every
item past their common start marks. What cannot be known (another scale, span or
placement, a node that measures what it sees, a pinned node) is the whole.
The host renders `after` with that `roi` and `write_at`s it over the last
frame.

**A host's view** (`gpu/view.rs`). A `GpuView` owns one window's picture in
the window's own pixels: `GpuView::new(session, spec, signal)` and
`show(request, to)`, `request.roi` being the window (the texture's size, its
corner the canvas pixel at texel (0, 0)), one picture left on the device. `to`
then holds the bits of `render` of all of `roi` written by `write_at` into an
empty texture. It compares the request with the last one's plan, which it kept
and does not plan again, and `Shown::drawn` says what it did: `Same` (nothing
differs: the held picture is copied to `to`), `Moved` (another corner: what
both windows show is copied inside the card, and at most two strips rendered,
with the one rectangle where what both show differs), `Changed` (that
rectangle alone) or `Whole`. It is `Whole` where what is to be drawn is more
than half of the window; where the two cannot be compared (another scale, time
or span, another cache, a node that is not exact, a pinned node, a fast path,
for an edit a plan past `EDIT_NODES`); and for a dithered signal into bytes
unless nothing differs, the noise being of the corner of the picture written
and not of the canvas. Texels the picture does not reach are zero.

No picture of the window is made or kept in floats where a part of it is drawn:
the view holds one texture of the window's format (a second from the first
scroll, a texture not being copied onto itself), where a rendered view is kept
as 12 bytes a pixel, 16 with alpha. A whole frame still renders the window in
floats, and lets it go. Pictures the cache keeps under a changed layer are
kept as ever. A call that fails leaves `to` as it was and the next draws all.
A view states its cache from one frame to the next; without one it names
resources itself and keeps no value. `FastPath::CheckLate` does not run late
in a view.

**The session:**
a `GpuSession` is the caller's, opened once from `GpuSpec { backend,
adapter }`. Opening compiles no kernel: a render compiles those it is the first
to need, together on its threads, and waits for them (a grade's chain holds only
the pixel kernels it runs until the whole one is there; the bits are the same), and `GpuSession::prepare` compiles every other on
the threads it is given, while renders run (a host calls it from a thread of
its own once its first picture is up), the fast paths' builds last. A kernel that does not build is that
render's error, kept: it would fail again.

A scene's kernel (`ops/scene.wgsl`) has six builds, so a first picture of a
scene waits only for what it holds. The scene's own data picks one as the work
is recorded (`OpSpec::build`):

| Build | Holds |
|---|---|
| `Bare` | solid meshes and their lights |
| `SolidUntextured` | and shadows, environments |
| `Untextured` | and see-through surfaces |
| `SolidLean` | textures, shadows, environments; nothing see-through |
| `Lean` | textures, shadows, environments, see-through surfaces |
| `Whole` | and traced reflections, filters wider than bilinear |

Without see-through surfaces a sample is the nearest solid's fragment or what
lies behind, with no walk of a blended list and nothing kept for one; with
`ShadeOnce` the samples that see one triangle are added together, its colour
times their count, and no colour is kept either.

Each leaves out only what the scene cannot take. A scene always runs its own build, never
another that happens to be compiled: two builds may differ in a sample's last bit
(700 of 17,000 samples by 1.2e-7 on an RTX 5060, none on an M2 Pro), and a picture may not depend on what was
drawn before it.

**Compiled kernels the host keeps.** On a device with wgpu's
`PIPELINE_CACHE` (Vulkan), every pipeline is made in one cache, and
`GpuSession::compiled()` returns what it holds: `PIXLKRNL`, the engine's
version and a zero, the length of wgpu's bytes (`u64`, little end first), their
SHA-256, then those bytes. `unsafe GpuSession::open_compiled(spec, &bytes)` is
`open` beginning from them. Empty bytes, other bytes, and bytes cut short or
changed are refused by `compiled`. Bytes of another engine version, card or
driver are no error: nothing is taken from them, and `compiled_used()` is false.
`compiled_used()` true says PIXL's and wgpu's headers matched; no driver says
what it then found. Metal keeps its own cache on disk: `compiled()` is `None`.
A host's device (below) keeps one only if it was made with the feature. No
sample differs. It is `unsafe` because the driver takes the bytes as compiled
code, and a SHA-256 finds damage, not a forgery. A backend or adapter that is not there,
a software one included, is refused by `gpu.backend` / `gpu.adapter`. A
device error or loss mid-render is an error, never a silent CPU rerun.
Exports stay on the CPU unless the caller places them. The 2026-10 spike
(M2 Pro, 2560 × 1707, Primary + Tone + HslBands) took 96.0 ms on 8 CPU
threads and 21.1 ms on the GPU, three quarters of it moving the frame,
which is why values stay resident. Tone's local Laplacian base (Paris,
Hasinoff and Kautz 2011, in Aubry et al.'s 2014 fast form) caps its
pyramid depth by the frame's shorter side and states that reach, so a
region is the full render, cut; `K` pyramids cost about `K · 4/3` frames.
The M1 8 GB is the lowest target, judged by memory, never run on.

## Scenes (`nodes/scene/`, S9; [scene.md](scene.md))

`Value::Scene` (meshes, image planes, lights, materials, world transforms)
and `Value::Camera` (a parameter value). World: right-handed, +Y up, camera
down −Z; the canvas frame is the world turned half a turn about X. A 2D
layer is the `z = 0` case: `SceneRender` of one unlit `SceneImagePlane` is
`Place`, sample for sample. `Comp::ordering` (`Painter`, `DepthSorted`)
picks the composite chain or one scene. glTF 2.0 imports through
`lower::gltf::graph_from_gltf`.

With a `RenderCache`, what a scene is drawn from is kept by what each part is
made from (a mesh's shape, the faces' table, the card's meshes, shadow maps,
materials, the reflections' tree), so a move, a recolour or a new light strength
makes again only what reads it ([scene.md](scene.md) "What an edit keeps").

| Kind | Ports → out | Payload (short) | Reach / exact | Replaces |
|---|---|---|---|---|
| `Camera` | transform → Camera | projection, depth_of_field, frame | — | `comp::Camera`, `place::Projection` |
| `SceneMesh` | transform?, joints (variadic), five textures? → Scene | geometry (primitive or `Resources::meshes` key), morph, skin, material | — | `value::Mesh` |
| `SceneImagePlane` | image, transform → Scene | resampler, opacity, shading | — | a 2D layer in 3D |
| `SceneExtrude` | geometry, transform?, five textures? → Scene | depth, bevel, sides, material, flatness | — | extruded text |
| `SceneLight` | transform? → Scene | light | — | `value::Light` |
| `SceneEnvironment` | image, transform? → Scene | brightness, background (`Hidden`, `Shown`) | the image whole | — |
| The deep kinds | [scene.md](scene.md) "Deep pictures" | | the output's rectangle / exact | — |
| `SceneMerge`, `SceneTransform` | scenes / scene, transform → Scene | — | — | — |
| `SceneShadow` | scene → Scene | shadow (`casts`, `receives`) | — | — |
| `SceneRender` | scene, camera → Image | antialiasing, shadows, reflections (`None`, `Traced`), exposure_stops, colour | the camera's frame / exact | the comp camera's parallax |
| `SceneDepth` | scene, camera → Plane(Depth) | empty_depth | the camera's frame / exact | — |
