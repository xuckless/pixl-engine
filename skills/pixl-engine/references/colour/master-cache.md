# The master cache

Up: [index](index.md). Related: [master](master.md), [raw](../raw/index.md), [convert](../convert/index.md), [errors](../node/index.md).
Full docs: docs/engine/master.md (The master cache). Example tests: bindings/node/__test__/smoke.test.mjs ("a render from a master cache is the original's"), tests/master_cache.rs.

PIXL can save the master at the point before the grade (after the decode, a gain map applied, orientation, the enhance chain and the lens) as a lossless float JPEG XL, and render from it byte for byte as from the original. It checks the cache against the request itself. Don't cache decoded floats yourself or invent a cache key beyond the source's SHA-256.

## Make it once, render from it many times

Use: `Encode` `{ MasterCache: { effort, threads } }`, `input: 'MasterCache'` (src/request.rs), `MasterCacheInfo` (bindings/node/types.d.ts), `SourceInfo.master_cache`, `probe` (bindings/node/lib.d.ts).

Making it is the render's own request with the sink, `pixel` and `encode` changed. Rendering is the render's own request with the cache as `source` and `input: 'MasterCache'`.

```js
const render = {
  /* ...the rest of the request: ../convert/index.md#the-whole-request */
  color: { Master: { headroom: true, peak: 'Measured', ceiling: 'Peak', reach: 'Measured', look: 'Colorimetric', float: 'LinearPixlRgb', companion: null } },
  metadata: { exif: true, icc: true, xmp: true, iptc: true },
  grade: null, framing: null, region: null, inspect: null,
}
const made = await pixl.convert({
  ...render,
  sink: { Path: cachePath },
  pixel: { depth: null, channels: null },
  encode: { MasterCache: { effort: 1, threads: 4 } },
})
// made.master_cache.source_sha256: key your cache folder by it

const out = await pixl.convert({ ...render, grade: myGrade, source: { Path: cachePath }, input: 'MasterCache' })
```

Traps:
- Making it refuses every field past the seam (`grade`, `retouch`, `region`, `resize`, `upscaler`, `overlays`, `output_sharpen`, `inspect`, `measure`, `sdr`, `dither`, a framing rotation, crop, transform or outside), any `color` but `Master`, `metadata` with any field `false`, a companion (`color.companion`), and a cache as its source. Send those on the render instead.
- A render from the cache must state what the cache was made with: `raw`, `enhance`, `lens`, `framing.orientation`, `pixel.channels`. A mismatch, or a cache made by another engine version, is `StaleCache` naming the field (`err.detail.StaleCache.field`): make the cache again. Codes: [node](../node/index.md).
- The engine cannot tell that a cache belongs to this original, or that a model or mask file at the same path changed. Key caches by the source's SHA-256 (`master_cache.source_sha256`) and drop them when those files change.
- `effort: 1` is the smallest and fastest at every size measured; the cache is bit-exact at every effort.
- `resampler: 'Ai'` and the plain decoders refuse a cache. `probe` with the cache's path reports `input: 'MasterCache'` and its record.
- A render from the cache reports no `raw`, `lens`, `enhance` or gain map read: read those from the report of the render that made it.
