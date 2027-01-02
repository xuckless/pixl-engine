# PixlRGB, proved

Lean 4 (v4.36.0) and Mathlib (pinned in `lakefile.toml`) proofs of what PixlRGB
claims, plus the float-level checks Lean cannot state, with the verdicts. The
proofs reason about exact transcriptions of the Rust; that each transcription
matches its Rust is checked by reading, not by a tool. 253 theorems, no
`sorry`, no `native_decide`. The headline theorems depend only on `propext`,
`Classical.choice` and `Quot.sound`. Every numeric claim is checked by the
kernel (`decide +kernel`) in ℚ, from the chromaticities as written.

## Running

```sh
sh tests/colour/fetch.sh                      # the CIE 1931 table (not committed)
python3 -I proofs/pixlrgb/gen_data.py tests/colour/cmf_1931.json \
  src/color/pixlrgb.rs proofs/pixlrgb/PixlRGB/Data.lean
python3 -I proofs/pixlrgb/gen_cert.py src/color/pixlrgb.rs proofs/pixlrgb/PixlRGB/GuardCert.lean
cd proofs/pixlrgb && lake exe cache get && lake build   # peak 8.7 GB (Locus)
python3 -I proofs/pixlrgb/gappa/gen.py --run            # needs gappa
python3 -I proofs/pixlrgb/numeric/guard_fuzz.py src/color/pixlrgb.rs [--before]
python3 -I proofs/pixlrgb/numeric/fp_bound.py
```

`PixlRGB/Data.lean` is generated and git-ignored: it holds the CIE table,
which this repository does not reproduce. On 2026-12-20 the modules were
compiled one by one with `lean -o` against a Mathlib build at the pinned
commit. `lake build` in this directory has not been run yet: it first downloads
Mathlib's cache.

## Verdicts

| Claim | Verdict | Where |
|---|---|---|
| Invertibility | **Proved.** det M ∈ (0.75155, 0.75156). `hdr::invert`'s cofactor formula gives the exact inverse (`Minv * M = 1`, `M * Minv = 1`), so RGB → XYZ → RGB is the identity in exact arithmetic. | `Space.lean` |
| White point | **Proved, exactly.** `M·(1,1,1) = D65` at Y = 1. The luminance weights sum to exactly 1; blue's is negative. A neutral `(c,c,c)` maps to `c·white`. | `Space.lean` |
| Gamut containment | **Proved, strict.** Every primary of sRGB, Display P3, Adobe RGB and Rec.2020 has all three PixlRGB coordinates > 0. PixlRGB's red is outside Rec.2020, so the containment is strict. All 152 vertices of the guard's visible range (`VISIBLE_RANGE_XY`) have coordinates > 6·10⁻⁶; the least is 6.295·10⁻⁶. | `Space.lean` |
| Physical realizability | **Proved.** All three primaries are imaginary: red has x + y = 1.0004 (Z < 0), green has x < 0, blue has y < 0. No non-negative spectrum has a primary's chromaticity. Conversely, every row of the CIE 1931 2° table (360–830 nm, 1 nm) is strictly positive in PixlRGB (the least is 3.2·10⁻¹⁰, at 800 nm). So every non-negative spectrum is ≥ 0 in every channel, and > 0 unless it is black. | `Realizable.lean` |
| Transfer function (V = L^(1/γ), γ = 144179/65536) | **Proved:** strictly increasing and continuous on [0, ∞), maps [0, 1] onto [0, 1], and decode∘encode = id both ways. **Also proved: it is not Lipschitz at 0.** For every K some L ∈ (0, 1] has encode L > K·L, which is the README's "steep near black". An error bound through it must be relative. Negative input never reaches the power: `cms`'s gamma curve sends r < 0 to 0. | `Curves.lean` |
| Domain safety (log, x^γ, √) | **Holds by inspection** (not machine-checked). Every `powf`/`ln`/`log2`/`sqrt` on a sample in `src/color` is behind a clamp or a branch: the PQ/HLG transfers clamp, the gamma and lift-gamma-gain curves are the identity below 0 (Pass 126b), CDL floors at 0, levels clamp, and the log curves switch to linear below a positive break. NaN goes into the identity branch or comes out NaN, and `sanity.rs` refuses it. | — |
| Zero-luminance singularities | **Holds.** `Guard::in_range` refuses Y ≤ 0 or X + Y + Z ≤ 0 before dividing by S. `pull` sends Y ≤ 0 to black before dividing by Y. `hdr::compress_gamut` runs only for 0 < y < 1, and `Curve::scale` divides only for s > 0. A fuzz of 274k pulled pixels (S ≤ 0, ±3·10³⁸, subnormals) found no NaN or ∞. | `numeric/guard_fuzz.py` |
| Compression: closure | **Display compressor proved.** For 0 < y < 1, every channel lands strictly in (0, 1) whether it moved or not, so the clamp after it is a no-op there. **Guard: rejected, then fixed.** In f32's subnormal band (every channel ≲ 2.2·10⁻³⁸) the pulled value rounded back onto the input, which is still not a colour, so `clip` could leave a non-colour. 8,801 of 274,208 fuzzed pulls failed. Fix: such a pull goes to black, the Y ≤ 0 rule (`Guard::pull`, `guard.wgsl`). After the fix: 0 failures. | `Curves.lean`, `numeric/` |
| Compression: invertibility | **Proved for both curves.** The display knee g(r) = K + (1−K)(1 − e^{−(r−K)/(1−K)}) is strictly increasing with g < 1, and `kneeInv` inverts it exactly both ways. The master's ACES-RGC curve h(x) = x/(1 + x^p)^{1/p} is strictly increasing with h < 1, and `hInv` inverts it. The whole pixel path is not invertible by design: the clamp outside 0 < y < 1 and the guard's pull are many-to-one. | `Curves.lean` |
| Core and neutral preservation | **Proved.** At or below the knee a pixel is unchanged. Neutrals never move: r = 0. Luminance is kept exactly (Σw = 1). The display knee joins the identity with slope 1 (C¹). With `Compression::new`'s scale, the reach R lands exactly on 1. | `Curves.lean` |
| Tone-map monotonicity | **Proved.** Reinhard is strictly increasing and its source peak lands on 1. Hable is strictly increasing: N(b)D(a) − N(a)D(b) = (b − a)(0.0675ab + 0.0084(a + b) + 0.001). In BT.2390's knee the Hermite spline collapses to ks + Δ(1 − (1 − t)³), with derivative 3Δ(1 − t)², zero only at the top. Its tangents sit exactly on Fritsch–Carlson's α² + β² = 9 boundary, so the whole EETF is strictly increasing for any target below the source. Not formalised: PQ's own monotonicity, and the MaxRgb/Luminance per-pixel scale. | `Curves.lean` |
| Edit laws | **Proved:** M(k·c) = k·M(c) and M(u + v) = Mu + Mv. A saturation about the stated luminance keeps Y exactly (`compress_lum`; Σw = 1 is proved for PixlRGB). The grade's own ops are not covered. | `Space.lean`, `Curves.lean` |
| Floating-point error (ΔE < 0.1) | **f32: holds with room. f16 intermediates: rejected.** Gappa and FPTaylor are not installed. Instead: a rigorous a-priori bound per move, ΔE2000 sampled under it (4000 colours × 8 sign patterns, Y ≥ 10⁻⁴). CPU move ≤ 1.5·10⁻⁵; GPU f32 move ≤ 7.6·10⁻⁵, so over a thousand chained moves before the linear bound reaches 0.1. PixlRGB stored as f16, then moved: up to 0.20, over the 0.1 target. PixlRGB amplifies rounding by its row sums (up to 4.16 into sRGB). The engine keeps PixlRGB in f32 throughout; f16 appears only in a caller's frame at GPU ingest. Keep it that way. | `numeric/fp_bound.py` |

## Second pass (2026-12-20): the guard, the published numbers, PQ

| Claim | Verdict | Where |
|---|---|---|
| The README's matrices | **Proved.** Every printed entry of all four matrices is within 5·10⁻¹¹ of exact. "Rec.2020 → PixlRGB, every entry positive": each entry lies in [10⁻⁴, 0.9999]. | `Spec.lean` |
| The ICC profile's numbers | **Proved.** The `chad` tag and all nine colorants are the nearest s15.16 to the exact Bradford adaptation (Little CMS's cone matrix and D50). Back through `chad` they are the matrix to 1.6·10⁻⁵, and INTEGER_GAMMA is the nearest s15.16 to 2.2. **README corrected:** the colorants are "at most 6.7e-6" from exact, but the largest gap is 6.7266·10⁻⁶. Now stated as 6.73e-6 (half step 7.63e-6). | `Spec.lean` |
| Margin, area shares | **Proved.** Every vertex of the guard's range is at least 4.5·10⁻⁶ inside each side. The locus's hull holds every CIE row, and its vertices are rows. The share of the triangle that is not a colour is 6.166% in u′v′ and 27.204% in xy. | `Spec.lean`, `Locus.lean` |
| The guard's polygon | **Proved.** It is strictly convex and counter-clockwise, y > 0 throughout, and D65 strictly inside. (x, y) ↦ (X/Y, Z/Y) keeps every edge test with the sign reversed (`cross_ac`: a projective map of determinant −1), so the pull's polygon is convex too. | `Guard.lean` |
| Quick accepts | **Proved sound.** Inside the inner polygon (every eighth vertex) ⇒ inside all 152 edges: a Farkas certificate per edge (`gen_cert.py`), checked by the kernel. Rec.2020 channels ≥ 0 ⇒ Y > 0, S > 0, inside every edge, exactly. Under rounding: any slack up to 10⁻¹⁴·Σ|r| still passes the 10⁻⁵ tolerance (`quick_accept_with_slack`). That the f64 slack is under 10⁻¹⁴ is `gappa/qa_*.g`. | `Guard.lean`, `QuickAccept.lean` |
| The pull's exit | **Proved, and the CPU changed to it.** On the ray from white the inside is exactly [0, k*], where k* is the least positive "along" over every edge line (`inside_iff`, `exit_is_boundary`). The CPU still tested where each hit fell on its segment, which only adds a rounding edge at a vertex. It now does what the device does. The fuzz still finds 0 failures. | `Guard.lean`, `Guard::pull` |
| Code ↔ proof | **Tested.** `the_matrices_are_the_proved_ones` holds the engine's f64 `rgb_to_xyz` and its inverse to Lean's exact fractions within 4 ulp of each row's largest entry. **Found:** Z's red weight (−5.1·10⁻⁴) is built by cancellation and is 130 ulp off relative to itself, 1.5·10⁻¹⁷ absolute. The bound is stated per row for that reason. | `src/color/pixlrgb.rs` |
| PQ | **Proved.** The inverse EOTF strictly increases, white (10 000 cd/m²) is signal 1 (c₁ + c₂ = 1 + c₃), and pq_eotf(pq_inverse_eotf Y) = Y for every Y ≥ 0. | `Curves.lean` |
| Tone map per-pixel scale | **Proved.** MaxRgb's one factor keeps every channel ratio, and the brightest channel lands on f(s). | `Curves.lean` |
| Rounding, rigorously | **Proved (Gappa 1.8.3)**, see the table below. | `gappa/` |

### Rounding (Gappa): every move into sRGB, P3 and Rec.2020, inputs in [−1, 1]³

The matrix constants are intervals 2⁻⁵⁰ wide around exact, so each bound holds
however the code builds its f64. A move is linear, so a pixel whose largest
channel is at most 2ᵏ has at most 2ᵏ times the bound.

| Path | Worst row | Bound |
|---|---|---|
| CPU (`hdr::apply_matrix`: f64 products and sums, one rounding to f32) | sRGB red | half an f32 ulp of the output plus 1.6·10⁻¹⁵: **correctly rounded** but for a tie |
| GPU, f32 dot product | sRGB red | 7.5·10⁻⁷ (≈ 3 ulp) |
| GPU, f32 with FMA | sRGB red | 6.9·10⁻⁷ |
| `Guard::in_rec2020`'s f64 channels | row 0 | 7.8·10⁻¹⁶, under the 10⁻¹⁴ `quick_accept_with_slack` needs: **that theorem now holds unconditionally** |

## Third pass (2026-12-20): the grade, the curves' joins, the master's path

| Claim | Verdict | Where |
|---|---|---|
| Saturation (`scale_chroma`: Primary, Vibrance, the saturation curves, CDL) | **Proved.** Luminance is kept when the weights sum to 1. A neutral is fixed. Two steps are one at the product, factor 0 is grey, and every channel difference scales by the factor (a negative one turns the hue 180°). CDL keeps Rec.709 luma, as the ASC specifies, not PixlRGB's. | `Grade.lean` |
| Primary's steps | **Proved.** Lift/gain end on lift and gain and strictly increase when gain > lift. Contrast fixes its pivot and composes by product. Exposure adds in stops. The gamma step (identity below 0, Pass 126b) is continuous and strictly increasing on all of ℝ, and 1/γ undoes γ everywhere. | `Grade.lean` |
| Vibrance | **Proved.** With the validated ranges its factor lies in [0, 2], so it never turns a hue. | `Grade.lean` |
| smoothstep, HSL bands | **Proved.** smoothstep lies in [0, 1] and its core increases. Each band segment starts on its band and ends on the next, and band 8 is band 0, so the blend is continuous around the circle. | `Grade.lean` |
| HSV | **Proved, a gap found.** A sector's channels lie in [v(1 − s), v], so a hue rotation keeps S and V. **An HSV saturation past 1** (HSL bands' s·(1 + a·w) at a > 0, the saturation curves) **writes a channel below 0**, and no colour has one in PixlRGB (`range_inside`). This matches Pass 126's signed-sample rule (no clamp), and the guard pulls the result. Whether a band should stop at s = 1 is an open decision. | `Grade.lean` |
| Curves' refine | **Proved.** The luminance-ratio move puts luminance exactly on f(y). | `Grade.lean` |
| The monotone spline | **Proved.** With tangents α, β ∈ [0, 3] the Hermite segment never decreases, and `Spline::new`'s rescale to α² + β² ≤ 9 implies that. The bound is tight: α = 3 + δ dips (`fc_tight`), so an f32 rescale that rounds past the circle can lose monotonicity by a rounding. | `Grade.lean` |
| White balance | **Proved.** Bradford takes the named white exactly to the target, the same white is the identity, and a → b → c is a → c. | `Grade.lean` |
| HLG joins | **Fixed and proved.** With the code's f32 constants the OETF stepped *down* 1.5·10⁻⁸ at 1/12, so it was not monotone. `hdr.rs` now computes c = ½ − a·ln 4a in f64 as BT.2100 defines it. Then, for any 0 < a < ¼: the pieces meet in value and slope (3 on both sides), the OETF strictly increases, and the inverse undoes it for every L ≥ 0. | `Joins.lean`, `hdr.rs` |
| sRGB joins | **Proved, kept.** The encode steps down 2.85·10⁻⁸ at 0.0031308, and Little CMS's reversed type 4 steps down the same way. The decode steps *up* 2.33·10⁻⁹ at 0.04045, so it is monotone. The two encode pieces cross twice, so a split between the crossings would step up. PIXL keeps Little CMS's arithmetic (item 21) because the step lies inside one 8-bit and one 16-bit code: no written code ever decreases. | `Joins.lean` |
| White-balance locus | **Fixed.** Kim et al.'s Planckian y steps 5.1·10⁻⁶ at 2222 K, tilting the tint direction 0.7° for 2221.5–2223 K. CIE daylight x steps −4.6·10⁻⁷ at 7000 K. Both pieces are now shifted to meet their neighbour, as the 4000 K join already was, and D65 (below 7000 K) is untouched. Planckian x above 4000 K was never read and is gone. | `Joins.lean`, `grade_run.rs` |
| The master's path (`Ictcp::path`) | **Proved.** c(0) is the neutral at the pixel's luminance: IPT's first row is (½, ½, 0) and its others sum to 0, LMS's rows sum to 4096, and Rec.2020 → PixlRGB keeps white. Every colour's LMS is positive (each vertex of the guard's range), so PQ never clamps and c(1) is the pixel. | `Ictcp.lean` |
| `boundary` (Illinois) | **Proved.** Whatever the number of passes, the returned point is inside (f ≤ 0), in [0, reach), given the caller's f(0) ≤ 0 (both callers check it). NaN fails `≤ 0` and counts as outside. | `Ictcp.lean` |
| `hold`'s soft move | **Proved, with a tested hypothesis.** r′ lies in [κ, 1) and never above r, so the colour lands at most at c_b and its chroma never grows. That is inside when the path's inside is one interval from the neutral. `numeric/ictcp_fuzz.py` finds that on 11,143 real-colour paths and 3,705 anywhere in the triangle, for sRGB, P3 and Rec.2020 at three peaks: never outside, at most 22 evaluations of the 96 allowed. | `Ictcp.lean`, `numeric/` |

### GPU kernels: what to prove and what to test

The GPU is held to a stated tolerance per op, not to bit-identity (CLAUDE.md). A
kernel computes the same mathematics as the CPU, so a kernel needs no Lean proof
of its own. What it needs:

1. **A Gappa bound per arithmetic chain.** That is the op's stated tolerance, and
   the CPU-vs-GPU test asserts it. Done for the matrix moves, the transfers, the
   compression and the straight-line kernels (fourth pass).
2. **Read for structure** where a kernel branches or loops: `guard.wgsl` (done,
   same algorithm as the proved CPU guard), `master.wgsl`'s `ic_*` search (must
   keep `boundary`'s invariant: only a value ≤ 0 moves `lo`), and `hsl_bands`'s
   sector choice.
3. **Domains.** Every `pow` in the WGSL is guarded (`v ≥ 0` with 0 special-cased,
   or a positive base), which WGSL leaves undefined otherwise. Metal's fast math
   (item 83) breaks IEEE assumptions, so a Gappa bound holds on Vulkan,
   and on Metal only where the opaque word keeps the expression.

A straight-line per-channel kernel (lift/gain, contrast, CDL, levels) needs only
(1).

## Fourth pass (2026-12-20): exports, the GPU's arithmetic, HSV, the bands

| Property | Verdict | Where |
|---|---|---|
| Every export is its standard | **Proved and tested.** The exact PixlRGB → sRGB, P3, Adobe RGB and Rec.2020 matrices keep XYZ, send white to white and invert exactly. Little CMS's joined matrix lies within 1e-12 of each. F32, 16-bit and 8-bit outputs match the standards' curves on 4,008 in-gamut colours per space, PixlRGB's own file included. | `Export.lean`, `cms::tests::every_export_is_its_standard` |
| Gamut containment between targets | **Proved.** sRGB ⊂ P3 and sRGB ⊂ Adobe RGB ⊂ Rec.2020. **P3's red is outside Rec.2020**: its Rec.2020 blue is in (−0.002, −0.001). P3 and Adobe RGB each hold a colour the other cannot. Each export matrix has a negative entry, so PixlRGB's own primaries leave every target. | `Export.lean` |
| A detour through another space | **Proved.** (C·A)⁻¹(C·B) = A⁻¹B: a move through XYZ (or any shared space) is the direct move. | `Export.lean` |
| Out of gamut | **Found, documented, unchanged.** `ConvertTo` maps no gamut. In F32 the sRGB curve keeps a negative on its toe, while a pure gamma sends it to 0 (Little CMS's type 1, `gammaCurve` proved monotone and invertible on [0, ∞)). Integers clamp per channel. Gamut compression belongs to `ToneMap` and the master. | `docs/engine/colour.md` |
| HSV round trip | **Proved.** rgb_to_hsv(hsv_to_rgb(h, s, v)) = (h, s, v) for h ∈ [0, 360), s ∈ (0, 1], v > 0, in all six sectors. That includes the ties at 60° and 180° that the code breaks red first, then green. So two hue rotations compose exactly. | `Hsv.lean` |
| HSL bands on the circle | **Proved.** One closed form (a ramp sum) equals every segment's blend on its closed segment, so the segment chosen at a centre never matters. Lifted to ℝ/360 it is continuous, 360° = 0° included. The GPU's choice (the last centre ≤ h, a rem_euclid of exactly 360 included) lands on the same function. | `Hsv.lean` |
| Spline in f32 | **Measured, no change.** 226 of the rescales land a rounding outside the circle. Forcing every one inside changes nothing: the same 164 of 400 random curves step down, by at most 2 ulp. That is the Hermite sum's own rounding, not the rescale. | `numeric/spline_f32.py` |
| `master.wgsl`'s `ic_boundary` | **Read.** It is the proved CPU `boundary`: only v ≤ 0 moves `lo`, a NaN counts as outside, and a secant outside (lo, hi) falls back to bisection. | — |

### The GPU's arithmetic (Gappa, `gappa/gpu.py`)

These are WGSL's stated accuracy, not a device's: + − × correctly rounded, x / y
within 2.5 ulp, and pow taken as exp2(y·log2 x) under log2's and exp2's stated
limits. The pow bound is first-principles, outside Gappa. On Metal these hold
only where the opaque word keeps the expression (item 83).

| Chain | Domain | Error | Bound |
|---|---|---|---|
| Primary: exposure, lift/gain, contrast | v ∈ [−0.25, 2], m ∈ [¼, 4], lift ∈ [−½, ½], gain ∈ [0, 2], contrast ∈ [0, 2] | absolute | 1.264e-05 |
| CDL: slope, offset | v ∈ [−0.25, 2], slope ∈ [0, 4], offset ∈ [−1, 1] | absolute | 7.153e-07 |
| sRGB decode | e ∈ [0.04045, 1] | relative | 5.088e-06 |
| sRGB encode | v ∈ [0.0031308, 1] | absolute | 2.664e-06 |
| gamma 2.2 (grey, PixlRGB) | v ∈ [2⁻¹², 1], decode and encode | relative | 1.429e-05 |
| gamma 2.4 (Rec.2020, Rec.709) | v ∈ [2⁻¹², 1], decode and encode | relative | 1.555e-05 |
| gamma 563/256 (Adobe RGB) | v ∈ [2⁻¹², 1], decode and encode | relative | 1.428e-05 |
| master compression, reach 1.25 | r ∈ (knee + 10⁻³, 1.25], knee 0.8573 | absolute | 9.940e-07 |
| master compression, reach 2 | r ∈ (knee + 10⁻³, 2], knee 0.8013 | absolute | 1.500e-06 |
| master compression, reach 64 | r ∈ (knee + 10⁻³, 64], knee 0.8000 | absolute | 2.168e-06 |

The CPU-vs-GPU tolerance per op should be at least these. A pow-based
transfer costs about 1.5e-5 relative, which is 60 times an f32 rounding and still
below a 16-bit code (1.5e-5 of full scale only at the top of the range).

## Fifth pass (2026-12-29): video frames

`ColorSpaceRef::Rec709` adds no new formula: it is the proved PixlRGB → sRGB
matrix (`Export.lean`) under the proved pure gamma, at 2.4, and the export test
holds it to both.

| Property | Verdict | Where |
|---|---|---|
| RGB ↔ Y′CbCr (`src/frame.rs`) | **Proved** for any luma weights with a sum below 1, which BT.601's, BT.709's and BT.2020's are: each direction undoes the other exactly, a grey has no colour, and in-range RGB has Y in [0, 1] and Cb, Cr in [−½, ½]. | `Yuv.lean` |
| Codes, limited range | **Proved.** At every bit depth those ranges land on 16–235 and 16–240 (times 2ⁿ), inside the sample, so nothing legal is clamped. | `Yuv.lean` |
| Codes, full range | **Proved, an edge stated.** A difference of +½ (pure red or blue) lands half a code past the top and is held there, as H.273's own equations with their clip do. | `Yuv.lean` |
| Camera log curves (`src/color/camera_log.rs`) | **Proved** for any constants: the logarithm, the straight toe, Apple's square toe above its zero and Canon's mirrored logarithm each invert, and a curve split at a cut does where the logarithm leaves it no lower than the toe arrives. That the published constants meet at the cut is checked by `log::tests`, not proved. Written 2027-01-01 and **not yet built** by Lean. | `Camera.lean` |
| Halved chroma (4:2:0, 4:2:2) | **Tested, not proved**: against closed forms at each siting, and both ways against FFmpeg's zscale (`tests/ffmpeg.rs`). | `src/frame.rs` |

### Still open

- Rust ↔ Lean is matched by reading, plus the matrix and export tests. No tool
  extracts the Rust.
- The CICP-derived profiles (transfers 1/6/14/15 → 2.4, 4 → 2.2, 5 → 2.8, 8 → 1)
  build through the same `profile_for` and the same gamma curve. The test
  covers the eight named spaces, not each CICP code.

## Semantic version

PixlRGB stays **version 1**: nothing in the space's definition failed. The
fix is to the guard, an engine algorithm, so it is a `fix(colour)`, not a
new version of the space.
