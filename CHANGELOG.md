# Changelog

## 0.24.0 (not released)

### New

* **A scene of many placed objects is planned quicker.** A node that reads
  parameters (a mesh's transform) is taken over from the last render with them
  where what makes them is unchanged too. The same plan, reports and keys.
* **A shadow map that is drawn every frame is quicker on the card.** A map
  and `SceneDepth` have a kernel of their own with nothing that shades, a texel
  whose tile lists nothing reads the card's mark and little else, only the
  tiles the casters reach are walked, and a map that changes frame after frame
  is no longer copied out to be kept (a scene that comes to rest draws it once
  more). The same bits.
* **Scenes of many small triangles are quicker on the card.** A triangle under a
  pixel high is drawn inside one that fits it closely, as a larger one is, not
  inside half of a box four times its size. The same bits.
* **A large graph costs the host less a frame.** The cache is locked once a
  pass, a string many payloads state is looked up once, a read only stamps its
  entry, and a node that names a resource is not hashed again while nothing it
  is made from changed. The same plans, reports and evictions.
* **Paths and letters are quicker to draw the first time.** A curve's chords
  are counted once and its points weighed from a table; a small path's tile
  lists are made with no buckets; and the filing divides and adds to its shared
  count less. The same words, the same bits, on both devices.
* **A 3D scene with nothing see-through has its own kernel on the card.** With
  shadows or environments, textured or not, it no longer carries the walk of
  see-through surfaces. The same sums in the same order. With
  `FastPath::ShadeOnce` it keeps no colour a sample: the samples that see one
  triangle are added at once.
* **The look at every sample is quicker on the CPU.** A run of samples is read
  as a slice and folded whole, which the machine does many at a time. The same
  sample named and the same count.
* **SVG blurs are quicker on the CPU.** Both passes sum a strip of 128 pixels
  through every tap before the next, each source sample widened once, and a
  blur of a picture with no colour (`SourceAlpha`, a shadow) sums the alpha
  alone. The same sums in the same order, so the same bits.
* **A flat page is encoded quicker on the CPU.** In the one-pass 8-bit
  `EncodeFrame`, a row that is the one above it is a copy of its bytes and a
  run of equal pixels one fill. The same bytes.
* **A large drawing opens quicker on the card.** A `Shapes` node's outlines and
  words are one cache entry, not two a path, and its paths are not hashed again
  after their digest. An edit of one shape starts from the last list and hashes
  nothing a shape. An SVG or PDF import moves each path and paint into its
  `Shapes`, with no copy. The same bits.
* **Ramps, pictures, masks and clips are laid quicker on the CPU.** A folded or
  `Shapes` layer weighs a span of a row first, reads its paint only where
  something shows, and lays it eight pixels at a time. The same bits.
* **SVG filters read and write by rows.** The source read, the moves between
  sRGB and linear light and the result are worked once a run of equal pixels,
  the result is written straight into the picture, and an offset by whole
  pixels copies rows. The same bits.
* **Fewer canvases copied on the CPU.** A picture cut or padded for a layer to
  be laid on is no longer copied a second time, and a `Composite` by itself
  writes its alpha where it lies. The same bits.
* **A placed photograph is quicker on the CPU.** An 8-bit grey or RGB `Still`
  that one `Place` alone reads, scaled, flipped, shifted or turned by quarters,
  is not made into a float picture: its codes are converted a row at a time as
  they are summed. No placed picture is copied into a border any more. The same
  bits.
* **A placed picture is quicker on the CPU.** A `Place` that only scales,
  flips, shifts or turns by quarters makes its resampling weights once a column
  and a row, and sums each source row once. The same bits.
* **A gradient ramp made by itself is quicker on the CPU.** Its shape is read
  once, its stops are walked from the last point's, and points as far along as
  the one before take its colour. The same bits.
* **A JPEG opens with less work.** The scan count before a decode finds its
  markers eight bytes at a time.
* **`FastPath::ReducedStills`.** A `DecodeFile` JPEG shown under half its size
  is decoded at 1/2, 1/4 or 1/8 by its own reduced inverse DCT.
* **A page is encoded for a screen in a fraction of the time on the CPU.** An
  interleaved 8-bit `EncodeFrame` with no dither, of an SDR signal that is a
  matrix and a curve, reads each code from a table and writes the frame in one
  pass. An 8-bit file's tables are made once a process. The same bytes.
* **Photographs on the card.** An 8-bit `Still` under a matrix or grey profile
  (a PDF page's JPEGs) now runs on the GPU: its codes go up as they are held and
  are read through the CPU's own tables and matrix there. A profile's tables are
  checked against Little CMS once while a render cache holds them, on both
  devices, with the same CPU bits.
* **SVG filters are quicker, and run on the GPU.** On the CPU a blur, offset,
  flood, blend, composite, merge or colour matrix works a row at a time, only on
  what is read, with the same bits. A filter of those and component transfers has
  a GPU kernel.
* **A 3D scene's picture in one pass less, or two.** Its samples are resolved
  where they are summed, and a scene laid on an opaque flat colour is laid by
  its own last dispatch. The same bits.
* **Four samples of a 3D scene are one pass on the card.** The card's triangles
  are drawn once and their planes cleared once, in place of a pass and a copy a
  sample. The same triangle a sample.
* **Less work a frame of a moving camera.** On the GPU, held shadow maps are
  copied by the encoder in place of two kernels over every texel, and a view the
  card draws whole bins nothing and uploads no list to expand. The same bits.
* **A window of its own.** `GpuView` owns a host's view in the window's pixels:
  each frame only what a scroll or an edit changed is rendered and written, a
  scroll shifting the rest inside the card, and no float picture of the window
  is made or kept for a part. The same bits as a whole render.
* **A RAW develop is quicker on many cores.** Each thread takes a band of rows
  through every step by itself, in place of every step being shared out and
  joined band after band. The same bits, at most eight bands in
  flight. LibRaw's mosaic is copied out on the caller's threads too.
* **A dragged mesh's shadows are the card's work.** On the GPU a shadow map's
  opaque casters are projected and drawn by the card, as the camera's view is,
  and a mesh's box is kept while it only moves: the host no longer projects,
  bins and uploads every caster for every map.
* **An edited scene makes again only what changed.** With a cache, a moved mesh,
  a changed colour or a changed light no longer remakes the whole scene's
  tables: the meshes' geometry, the faces' table, the materials and the shadow
  maps are each kept by what they are made from.
* **Path coverage is quicker on the CPU.** It is read a run of a row at a time:
  a run wholly inside or outside a path is worked out once, a segment's
  crossing once a row, a stroke's far segments not at all, and a solid paint is
  laid a run at a time. The same bits.
* **Drawings are quicker on the CPU.** A chain of layers is laid on one canvas:
  fills, strokes, text and gradient ramps where they lie, with no picture of
  their own, and pictures, groups and filter results in any blend mode, with no
  copy of the canvas a layer. Each sample is checked as it is written. The same
  bits.
* **Less host work before the card draws paths.** A worker files path after
  path in the same arrays and writes each segment's words at once, and a path
  is flattened and named for the cache with less arithmetic and hashing. The
  same words.
* **A scrolled view draws only what is new.** With a cache, a picture left on the
  GPU starts from the last view of it and renders only the strips a scroll shows,
  the same bits as the whole view.
* **An edited view draws only where it changed.** The same, where a box, a shape,
  a sprite or a layer's opacity changed: the rectangle it can differ in is drawn
  over a copy of the last view, the same bits as the whole. `changed_rect` is as
  small for those edits: it was the whole of what the node draws.
* **Reflections and the sky.** A scene's environment can be drawn as its background,
  seen through the camera's lens, and a surface can mirror the scene itself: one
  traced bounce, on the CPU and the GPU.
* **glTF:** a second set of texture coordinates, `KHR_texture_transform`,
  `KHR_materials_emissive_strength` and sparse accessors.
* **SVG in:** a symbol's `refX` and `refY`, markers, `paint-order` and
  `vector-effect: non-scaling-stroke`.
* **Design:** margins from an aspect ratio, a vector network's points edited, and
  where a token is used.
* **The C interface is a contract.** `pixl_abi_version` and `pixl_version` say what a
  library is, `bindings/c/pixl.abi.json` holds every function and layout, and a
  change that breaks it fails the check.
* **Node:** a wrapper over the C interface in `bindings/node`, built from source and
  not published.
* **Every public item is documented**, with its unit, its range and what is refused.
* **The kernels run on WebGPU:** the parity suite passes on Dawn, Chrome's WebGPU, on an
  RTX 5060 (`webgpu-mirror`, a test instrument). The engine itself is not built for the
  web yet.
* **Codecs and camera RAW are Cargo features**, with a named set for each platform. A
  format left out of a build is refused by the feature that reads it.
* **An encoder's frame made on the GPU.** `EncodeFrame` runs where its placement says, in
  every layout, with dither and gamut compression, and only its bytes are read back. A
  drawing brought back for a window takes 7 ms where its floats took 14; a 4K video frame 22
  where they took 34. **Under a GPU placement** one that states an HDR signal or an ICC
  profile is now refused by its node: name it in `cpu_nodes`.
* **A plan is taken up from the last one.** With a cache, a render plans again only what the
  caller changed since the last. Together with a leaner plan, a shape dragged among 1,000
  takes a third less time, a PDF or SVG page zoomed a fifth less. `Op::times` answers `None` for
  an op that reads at its own time, `Op::reaches` fills a list it is given, and
  `PlanCx::inputs` is a slice.
* **`Shapes`:** many filled and stroked paths as one node, the picture of a
  `VectorFill`, `VectorStroke` and `Composite` of each; one run on the GPU, and an
  edit of one shape files only that shape again, and names and copies it alone (`Kept`).
* **Breaking: what an SVG or PDF import's graph looks like.** Three or more plain
  paints one after another are one `Shapes` node, not three nodes each; it is
  named `first..last` and its items are the paths in paint order
  (`docs/engine/import.md`). The same pixels, but for the rounding of an SVG fill
  and stroke that shared a layer.
* **A PDF page is read quicker:** a colour stated again is converted once, an ICC
  space is read once, and no resource dictionary is copied for each operator.
* **`Resources::empty()`**: resources with nothing under any key.
* **Edges are the area covered.** A fill's or a stroke's coverage is the area of the pixel inside
  it, on the CPU and the GPU: hairlines and small text keep their weight wherever they lie, and an
  edge is one output pixel soft at any zoom. Edges on diagonals and curves move a little.
* **Into an app's own window:** a `GpuSession` on the host's own device (`on_device`, `on_metal`,
  `on_vulkan`), a picture written into its texture in the display's primaries, and `changed_rect`, the
  part that differs from the last frame.
* **One HDR master for everything:** `graph_with_master` takes a timeline, a comp or a scene through
  the look, ceiling, tone map and gamut step a photo takes, with one stated peak a clip;
  `measure_light` finds it (MaxCLL, MaxFALL).
* **A frame written into the host's own texture is not waited for:** at most two copies stay
  unfinished on a session. `GpuTexture::write_at` takes the canvas pixel at the texture's corner
  (`origin`, `[0, 0]` as before), for a scrolled view.
* **3D in a comp:** lights, models and extruded text as layers, shadows, depth and tilt over time,
  cameras that move, turn, blur by depth and take over from one another. `SceneShadow` says what a
  node casts and receives.
* **PDF in:** encrypted files with a stated password, layers switched as stated, annotations and form
  fields drawn and reported, named character maps and fonts the caller gives.
* **SVG in:** `filter`, every Filter Effects 1 primitive and the CSS functions.
* **PSD in:** 16 and 32 bits, CMYK, Lab, vector masks, density and feather, fill opacity, Blend If,
  knockout, fill layers and layer effects.
* **Frames:** the cameras' log curves by name (Apple Log, S-Log3, V-Log, LogC3, LogC4, Canon Log 3),
  planar RGB, Y410, `r210`, interlaced fields.
* **Animation and sound:** keys put in, moved and taken out with the curve kept, automatic handles, a
  path that drives any parameter, a timecode read back, equal-power fades.
* **Measures:** statistics weighted by a mask, focus, motion blur and look-alikes, how much of each
  frame a merge used, and which nodes made a region inexact.
* **An example for every port** that runs: a decoder, an encoder, an effect, a model
  and a generative model. `examples/sessions.rs` times an app's work: frames a
  second and response time.

* **Fast paths, each one stated:** `GpuTarget::fast` names the quicker ways a render may
  take to nearly the same picture, for a view while it moves; the graph does not change,
  and the report says what ran. The first is `FastPath::HardwareEdges`: a 3D scene takes the
  graphics card's own edges, and a frame of it takes up to a quarter less time.
* **`FastPath::ShadeOnce` and `FastPath::MipTextures`** for a 3D scene on the GPU: a
  triangle is shaded once a pixel, edges as fine as ever; and textures are read from
  levels halved on the card. With `HardwareEdges` too, four samples are found in one pass.
* **`FastPath::CheckLate`:** the same bits, and `render` returns once the work is submitted, not
  once the card has said every sample is a number. A bad one is refused by the next such render,
  by `GpuSession::settle` or by a read back. For a render whose outputs all stay on the device.

### Faster: the same picture

* **Photographs on a page.** A still larger than it is (a zoomed page) is resized
  only where asked and its larger copies are not kept, so its 32-bit picture stays
  in the render cache and no zoom converts it again. 8-bit RGB is taken to the
  working space eight pixels at a time, and an ICC profile's tables are built once a
  picture. A PDF page's JPEGs are decoded side by side. The same bits.
* **Uneven cores no longer wait for the slowest:** shared work is cut in four runs a
  thread, and a thread takes the next when it is done with one.
* **Eight-bit files:** a sample's step is read from a table, so a photo's JPEG is written in
  about half the time.
* **A window's picture:** its eight-bit pixels and a run of plain solid fills each have a
  short GPU kernel of their own.
* **A long render goes to the GPU in parts:** two wait at most, and a cancel is read between
  them.
* **With a render cache,** optical flow's block searches and a file's decoded tiles are kept
  from frame to frame, and pictures make room before the small states that make them.
* **A grade's measurements are taken once** and used by every part of the picture.
* **A masked group of layers** on the GPU runs only over what its mask can show.
* **On the GPU a flat ground costs no pass:** an opaque `Solid` under layers, sprites or boxes
  is not made and not read; what lies on it starts from its colour.
* **A changed node is named from its values**, not from a JSON text of it: a host that
  replaces a node of thousands of boxes each frame waits less.
* **On the CPU:** layers, blurs, warps, liquify, video frames, optical flow, scenes' textures, shadow
  maps and reflection trees, groups and edits no longer copy or work out again what they have. Found
  by reading the whole engine for a faster way that only some callers took.
* **On the GPU:** glows and plane blurs read their weights from a table, a resize works each weight
  once, and a parsed `.cube` table is kept between renders.

* **3D scenes:** the device makes a view's tile entries itself, so the host prepares a
  frame of many triangles in less time.
* **Graphs of thousands of nodes** are planned in less time: a transform or a number a node
  reads is worked out directly, and a long list of edits finds its nodes once. 1,000 moving
  sprites take a tenth less time a frame.
* **A crop, a retime or a switch that cuts nothing** hands on its picture on the GPU; it was
  copied. Every document, comp and timeline ends in one: three graded 4K tracks take a fifth
  less time a frame, a layer moved among ten too.
* **Shapes drawn over a kept picture** on the GPU start from it in the same pass; it was copied
  first. A drawing panned and zoomed takes up to a fifth less time a frame.
* **A timeline track's first clip** on the GPU is drawn straight onto nothing, not onto a
  clear picture made for it.
* **Straight edges:** a path's straight side is one edge however long, not a piece every
  two pixels, so shapes, letters and extruded text have far fewer to walk.
* **Zooming a drawing:** a gradient is painted only where its shape can show, not
  over the whole page.
* **With a render cache, only what changed is made again:** a source's whole picture is
  kept and panned over; `Retouch` reruns the steps from the last change; a moved camera
  reuses the scene's faces, materials, shadow maps and reflection tree.
* **A dab on a layer no longer redraws the layers under it:** with a render cache they
  are drawn once, whole, and each dab's part is cut from that picture.
* **Shapes, strokes, text and layers** that are only composited are made around their own
  outline, and a path is flattened once.
* **3D:** a frame is prepared on the caller's threads, its tiles filled by runs of
  triangles. On the GPU a triangle is read only where it covers, a pixel's samples are
  taken in one dispatch, and a picture the GPU made is drawn on a layer without coming
  back to the host.
* **A moving camera costs less:** each vertex is projected once.
* **Blurs on the GPU** (feathered masks, dehaze, guided filters) read memory along rows.
* **Denoise on the GPU** measures the noise there and reads back a few numbers, not the
  picture; with a render cache a dragged strength reads nothing back.
* **`PixelSource`, `Still` and `RasterImage` run on the GPU** where placed there; their
  samples go up once, so a zoom uploads nothing. An ICC profile keeps them on the CPU.
* **Grades on the GPU take fewer passes:** a picture's three channels are blurred together,
  and ops that touch different planes share a pass. With a render cache a drag starts
  again from the picture before the op dragged, and Dehaze keeps the light it found.
* **See-through 3D layers** are gathered in one walk a sample, eight at a time, not one a
  layer.
* **Layers on the GPU share a pass:** masked, moved and in any blend, up to six pictures and
  masks a pass, and a cached picture under them is no longer copied first.
* **Shapes seen through clips, filled and stroked, or filled with a gradient** are drawn with
  the plain ones in one pass on the GPU.
* **Zooming and panning vector art and text:** a path's tiles are fixed to the page, so a zoom
  sorts nothing again until it has doubled and a pan never does; with a render cache the
  paths' words stay on the GPU, and only new ones go up.
* **Pictures on a zoomed page** that are read on the CPU (an ICC profile's) go to the GPU once
  and are resized there, not resized on the CPU and uploaded at every step.
* **Opening the GPU** compiles nothing, 0.2 s in place of 14 with an empty driver cache (RTX
  5060): a render compiles the kernels it is the first to need, and `GpuSession::prepare`
  (`gpu_prepare` in C) compiles the rest on threads the caller gives. Those a render needs are
  compiled together, a grade's only for the operations it has: a photo's first picture 0.8 s
  in place of 4.3, a brush's 0.9 in place of 5.4, a page's 0.6 in place of 2.4.
* **Bringing a picture back to the CPU** costs less than half: the buffers it lands in are kept
  between renders, and it is copied out on the caller's threads.
* **Layers and 3D on the GPU** no longer pay for what they do not use: the wide filters that shrink
  a picture, and a scene's rays, are left out of the kernel where none is needed. A ten-layer 4K
  comp takes 12 ms a frame in place of 23 on an RTX 5060.
* **Reflections on the GPU** trace in about six tenths of the time: the tree of triangles is split
  where its boxes come out smallest, and a ray walks the nearer one first. A 3D triangle's depth
  is made only where something is compared with it.
* **Large graphs:** a render borrows each node's payload, no longer copying it, asks a node's
  ports and validity once, and writes a field's name only to refuse it. A value a zoom cannot
  change (an outline, laid out text, a transform) is found again at every scale.
* **A picture is made only where it has paint**, through a move, a 3D pose, a mask, a blur, a
  crop, a brush or a grade: a small shape on a large page costs its own size
  (`Op::takes_short`, `Op::moved`).
* **3D layers and textures on the GPU** read only the texels that weigh anything, and pass
  over the clear parts of a picture.
* **Fixed: a comp layer's mask moved** when a layer below it hung over the canvas's edge. A
  mask of shapes alone is also kept while the layers below change.
* **The heal brush solves faster:** its preconditioner is 32-bit, the answer and its stop
  test still 64-bit, and a spot moved without changing its shape only solves.
* **Zooming pages and drawings:** shapes are prepared on all the caller's threads, outlines
  and glyph runs are no longer made again at each scale, and a render walks its nodes
  with far fewer lookups and allocations.
* **3D on the GPU:** the card's triangle hardware finds the opaque triangles, so a moved
  camera no longer makes the host project and bin them.
* **A mesh outside the view costs next to nothing:** it is not projected, and a
  triangle off the picture is not uploaded.
* **A run of moved layers is drawn by one GPU command.**
* **A moved or scaled picture is sampled for less on the GPU:** each texel is looked up
  once, and Bilinear has no tables. Copies and the check of each finished picture too.
* **Paths laid one over another are drawn by one command,** and with a render cache one
  that stands still is not worked out again.
* **A stack of layers is drawn on one picture on the GPU,** made at its final size, not copied
  larger step by step.
* **A picture wholly under an opaque one is not made:** a layer or a track laid plainly
  over all that is asked of it hides what is under it, where the source states its
  frames: the lower track of a timeline is not decoded.
* **GPU blurs cost the same at any radius:** a feather and dehaze's means slide a sum. A
  GPU feather is now the CPU's bit for bit.
* **Dehaze on the GPU reads back the pixels it measures, not the picture.**
* **GPU layers** hold six weights an axis where nothing is made smaller.
* **GPU memory:** a render reuses its buffers by size, and an upload neither submits nor
  copies twice.
* **GPU checks:** with a render cache, a picture is checked when it is an output, read on
  the host, or first read from the cache, not each time one is made. A report lists the
  checks that ran.
* A heal is solved by one set of threads, and a node that did not change is not written
  out as JSON for each render.
* **A heal takes fewer cycles:** conjugate gradients preconditioned by the multigrid
  cycle, to the same tolerance.
* **Less work every frame:** blends, grades and frames in a built-in colour space build
  no colour profile after the first, and a graph of many nodes is planned with fewer
  lookups and no names it does not use.

### Changed: a picture may differ

* A region of a picture under an `Adjustment` with Dehaze or Denoise is the full render's cut; the op
  measured the region alone.
* On the GPU, glows, mask edges and plane blurs use the CPU's own weights: nearer it, in the last
  bits.
* A vector layer in an auto layout hugs its shape, not its canvas.
* A closed stroke with a width profile covers what any part of its path reaches with
  its own width, as an open one does: no seam where two sides are as near.
* A butt end of a stroke is antialiased, and dashes stay open at a curve's joints:
  they used to fill a gap shorter than the stroke is wide.
* Below full scale every picture and every length in pixels is made at that scale, so
  a small preview shows what the full picture does. A crop there cuts the same part.
* A warp or a push on text spans its letters, on a styled shape its shadow too.
* **A picture given a new alpha** (`SetAlpha`) and then composited shows wherever the new
  alpha does; it was cut to where the old one was.

### Breaking

* `wgpu` is 31, and re-exported as `pixl_engine::wgpu`.
* A `PdfImportRequest` states `password`, `layers`, `annotations`, `cmaps` and `fonts`.
* A `MemoryFrame` states `fields` (`Progressive` for a whole frame), in C's frame source too.
* `graph_from_timeline_with` takes a `master`, and `CompOptions` states `master`, `cuts` and
  `shadows`; a `Camera` states its rotation, lens and animation and is no longer `Copy`.
* An audio clip states `fade_shape`, `Runtime::swap` takes one, and a drop-frame timecode is
  written with `;`.
* `GpuTextureSpec::sample` is a `GpuTexel`, which has the displays' 8-bit orders too.
* `SceneExtrude` states `flatness`.
* `EnvelopeState::next` takes the envelope's `steps`, `Svf::next` its `gain`.
* `GpuTarget` has one more field, `fast`: empty for the exact picture. In the C interface a
  render's `placement` is `{"Gpu": {"fast": [], "device_outputs": []}}` in place of `"Gpu"`,
  and `PerNode` has the same two fields. `device_outputs` names kept outputs that stay on
  the GPU.
* `FrameProvider` has one more required method, `describes`: every frame's
  `MemoryFrame` where it is known before any is decoded, else `None`. A frame that
  differs from it is refused by `key`.
* `Op::brings_picture` is `Op::brings`, which says whether the picture comes `Whole` or
  in `Part`; `Op::pictures` says what a node does with the samples of one.
* `Node::kind` is a `graph::Kind`: build it with `.into()` and match on `&*node.kind`.
* `Value::Geometry` holds a `graph::Geometry`.
* `SceneRender` and `SceneDeep` state `background` and `reflections`; a texture's
  sampler states `coordinates`, and a mesh `second_uvs`.
* Two variables of one name in a set of tokens are refused.
* One spelling, **colour**, in every public name and JSON field: `ColorPolicy` is
  `ColourPolicy`, `ColorSpaceRef` `ColourSpaceRef`, `ColorSource` `ColourSource`,
  `ColorReport` `ColourReport`, `AddColor` `AddColour`, `SelectiveColor`
  `SelectiveColour`, `ColorGrade` `ColourGrade`, the blend modes `Colour`,
  `ColourBurn`, `ColourDodge`, `DarkerColour` and `LighterColour`, `PixlError::Color`
  `PixlError::Colour`, and every field `color` is `colour`.
* `Subsampling::None`, `Half`, `Quarter` are `Yuv444`, `Yuv422`, `Yuv420`.
* `Chroma::Full`, `Wide`, `Half` are `Yuv444`, `Yuv422`, `Yuv420`.
* `FrameChroma::Full`, `Half`, `Quarter` are `Yuv444`, `Yuv422`, `Yuv420`.
* `PixlError::invalid_public` is `PixlError::invalid`.
* `Rational::from_fraction` is `Rational::new`.
* `FrameRate::new` returns an `Option`, reduced; `FrameRate::FPS_60000_1001` is `FPS_5994`.
* `SourceInfo::orientation` and `exif_orientation` are `Option`: `None`, not 0, when
  the file states none. `DngInfo::baseline_exposure` too.
* A `Framing` node states `exif_orientation_reset`, and `EncodeFile` states `direct`
  (`null` for none).
* `GainMapSpec::hdr_capacity_max` is `MapRange::Stated`'s `hdr_capacity_max`.
* `LossReport` is `source_bits`, `output_bits` and `quantisations`: `dither`,
  `single_float_pass`, `resampled`, `warps`, `channels_changed`, `depth_narrowed`,
  `colour_transformed`, `graded`, `lossy_encoder`, `chroma_subsampled` and
  `synthesised` are removed (none was ever set).
* Glyph `rotation` (radians) is `rotation_radians`.
* `Cloth::stretch` and `bend` are `stretch_compliance` and `bend_compliance`.
* The text `LayoutSpec` is `TextLayoutSpec`; the enum of nine families, `SelectiveColour`
  until now, is `ColourFamily`.
* `pixels_under_min_dot_nonzero` is `samples_under_min_dot`.
* `StrokeAlign::Center` and `FrameSiting::Center` are `Centre`.
* `TextFont::Builtin` and `Caller`, `GlyphFont` and `GlyphDef` are removed: they were
  always refused. State `TextFont::Resource`.
* `RadialGradientFill` refuses a `radius` of 0.
* Refused fields: `SeamCarve`'s zero `target_height` is `target_height`, `PlaneBevel`'s
  angle `angle_degrees`, `PixelSource`'s buffer `pixels/<key>.channels` or `.samples`.

## 0.23.0 (2026-12-30)

The first public release: one media engine for photo, video, sound, vector, type,
design, 3D and effects, under MPL-2.0, in Rust and C.

### Libraries

| Platform | File |
|---|---|
| Linux, x86-64 (glibc 2.35 or later, AVX2) | `pixl-0.23.0-linux-x64.tar.gz` |
| Windows, x86-64 (AVX2) | `pixl-0.23.0-windows-x64.zip` |
| Mac, Apple silicon (macOS 12 or later) | `pixl-0.23.0-macos-arm64.tar.gz` |
| iPhone and iPad (iOS 16 or later) | `pixl-0.23.0-ios.tar.gz` |
| Android, arm64 (Android 10 or later) | `pixl-0.23.0-android-arm64.tar.gz` |

One file each, with its header and licences. On Linux, Windows and the Mac a C
program has linked it and opened a photo. The iPhone, iPad and Android libraries are
built and have not run on a device yet.

### What is in it

* **One graph.** Every photo, clip, title and synth is a node with a permanent ID;
  every setting can be a curve over time; an edit touches one thing and has an exact
  inverse.
* **Photo:** RAW development, grading, masks, HDR, gain maps, retouching and lens
  corrections, in PixlRGB, a wide working space whose formulas are proved in Lean 4.
* **Video and effects:** timelines, speed curves, transitions, comps, keying,
  tracking, stabilising.
* **Sound:** synth, sampler, effects, patterns, automation, FLAC, and a live player
  that never allocates.
* **Design, vector and type:** paths, brushes, OpenType, auto layout, components,
  print; SVG, PDF, AI, PSD and Lottie in.
* **3D and simulation:** scenes, lights, shadows, glTF, particles, cloth, fluid.
* **CPU and GPU:** the CPU's output is identical at any thread count; the GPU (Vulkan
  and Metal) is held to it within stated tolerances, tested on an RTX 5060 and an
  M2 Pro.
* **Your own codecs and models:** any decoder or encoder plugs in from Rust or C, and
  AI models through three ports ([the guide](docs/guide/bring-your-own-codec.md)).

### Know before you use it

* The libraries hold no HEIC or AVIF decoder and no AVIF encoder. Decode those with
  the system's own decoder and pass the pixels; iPhone and iPad read them through
  Apple's. From source, the `libheif` feature does both.
* No app has shipped on the video, sound, design or 3D parts yet, and speed at 120 Hz
  or 4K playback has not been measured.
* Intel Macs, Linux on ARM and the web have no library yet.
