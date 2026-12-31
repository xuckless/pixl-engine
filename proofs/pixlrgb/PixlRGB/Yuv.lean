import Mathlib

/-!
# Y′CbCr frames (`src/frame.rs`): BT.601, BT.709 and BT.2020 (non-constant)

The two directions as `MemoryFrame::read` and `Encoded::write` compute them,
over ℝ, for any luma weights with `kr, kb < 1` and `kr + kb < 1`.
-/

namespace PixlRGB.Yuv

/-- `Y = kr·R + (1 − kr − kb)·G + kb·B`. -/
def luma (kr kb r g b : ℝ) : ℝ := kr * r + (1 - kr - kb) * g + kb * b
/-- A colour difference: `(c − Y) / (2(1 − k))`, `k` that channel's weight. -/
noncomputable def diff (k y c : ℝ) : ℝ := (c - y) / (2 * (1 - k))

/-- The way back: red and blue from their differences, green from what is left. -/
def outer (k y d : ℝ) : ℝ := y + 2 * (1 - k) * d
noncomputable def green (kr kb y r b : ℝ) : ℝ := (y - kr * r - kb * b) / (1 - kr - kb)

theorem outer_diff {k : ℝ} (hk : k < 1) (y c : ℝ) : outer k y (diff k y c) = c := by
  have : (1 - k) ≠ 0 := by linarith
  unfold outer diff; field_simp; ring

theorem diff_outer {k : ℝ} (hk : k < 1) (y d : ℝ) : diff k y (outer k y d) = d := by
  have : (1 - k) ≠ 0 := by linarith
  unfold outer diff; field_simp; ring

/-- **RGB → Y′CbCr → RGB is the identity**, green included. -/
theorem green_luma {kr kb : ℝ} (h : kr + kb < 1) (r g b : ℝ) :
    green kr kb (luma kr kb r g b) r b = g := by
  have : (1 - kr - kb) ≠ 0 := by linarith
  unfold green luma; field_simp; ring

/-- **Y′CbCr → RGB → Y′CbCr is the identity**: the luma of what was rebuilt is
    the luma it was rebuilt from (`diff_outer` gives the differences). -/
theorem luma_green {kr kb : ℝ} (h : kr + kb < 1) (y r b : ℝ) :
    luma kr kb r (green kr kb y r b) b = y := by
  have : (1 - kr - kb) ≠ 0 := by linarith
  unfold green luma; field_simp; ring

/-- A grey has its own value as luma and no colour, so white is `(1, 0, 0)`. -/
theorem luma_grey (kr kb v : ℝ) : luma kr kb v v v = v := by unfold luma; ring
theorem diff_grey (k v : ℝ) : diff k v v = 0 := by unfold diff; simp

/-- In-range RGB has luma in `[0, 1]`. -/
theorem luma_range {kr kb r g b : ℝ} (hr : 0 ≤ kr) (hb : 0 ≤ kb) (h : kr + kb < 1)
    (r0 : 0 ≤ r) (r1 : r ≤ 1) (g0 : 0 ≤ g) (g1 : g ≤ 1) (b0 : 0 ≤ b) (b1 : b ≤ 1) :
    0 ≤ luma kr kb r g b ∧ luma kr kb r g b ≤ 1 := by
  have hg : 0 ≤ 1 - kr - kb := by linarith
  unfold luma
  constructor
  · positivity
  · nlinarith [mul_le_mul_of_nonneg_left r1 hr, mul_le_mul_of_nonneg_left g1 hg,
      mul_le_mul_of_nonneg_left b1 hb]

/-- **In-range RGB has its differences in `[−½, ½]`**, so no legal colour is
    clamped when it is written. Red's; blue's is the same by symmetry
    (`luma_swap`). -/
theorem diff_range {kr kb r g b : ℝ} (hb : 0 ≤ kb) (h : kr + kb < 1)
    (r0 : 0 ≤ r) (r1 : r ≤ 1) (g0 : 0 ≤ g) (g1 : g ≤ 1) (b0 : 0 ≤ b) (b1 : b ≤ 1) :
    |diff kr (luma kr kb r g b) r| ≤ 1 / 2 := by
  have hg : 0 ≤ 1 - kr - kb := by linarith
  have hk : 0 < 2 * (1 - kr) := by linarith
  unfold diff luma
  rw [abs_le, le_div_iff₀ hk, div_le_iff₀ hk]
  constructor
  · nlinarith [mul_le_mul_of_nonneg_left g1 hg, mul_le_mul_of_nonneg_left b1 hb,
      mul_nonneg (by linarith : 0 ≤ 1 - kr) r0]
  · nlinarith [mul_nonneg hg g0, mul_nonneg hb b0,
      mul_le_mul_of_nonneg_left r1 (by linarith : 0 ≤ 1 - kr)]

theorem luma_swap (kr kb r g b : ℝ) : luma kr kb r g b = luma kb kr b g r := by
  unfold luma; ring

/-! ## The three standards' weights meet the hypotheses -/

/-- `(kr, kb)` as `YuvMatrix::weights` states them. -/
def bt601 : ℚ × ℚ := (299 / 1000, 114 / 1000)
def bt709 : ℚ × ℚ := (2126 / 10000, 722 / 10000)
def bt2020 : ℚ × ℚ := (2627 / 10000, 593 / 10000)

theorem weights_ok : ∀ w ∈ [bt601, bt709, bt2020], 0 < w.1 ∧ 0 < w.2 ∧ w.1 + w.2 < 1 := by
  decide +kernel

/-- Green's weights are the ones the standards print. -/
theorem green_weights : 1 - bt601.1 - bt601.2 = 587 / 1000 ∧
    1 - bt709.1 - bt709.2 = 7152 / 10000 ∧ 1 - bt2020.1 - bt2020.2 = 6780 / 10000 := by
  decide +kernel

/-! ## Codes -/

/-- A code from a value and back, as `Scale` does it before rounding. -/
theorem scale_inverse {span : ℝ} (h : 0 < span) (zero v : ℝ) :
    ((v * span + zero) - zero) / span = v := by field_simp; ring

/-- At `b = 8 + n` bits in limited range, luma's `[0, 1]` lands on
    `[16·2ⁿ, 235·2ⁿ]` and a difference's `[−½, ½]` on `[16·2ⁿ, 240·2ⁿ]`: both
    inside the sample, so the clamp after rounding moves nothing. -/
theorem limited_codes (n : ℕ) :
    ((0 : ℚ) * (219 * 2 ^ n) + 16 * 2 ^ n = 16 * 2 ^ n) ∧
    ((1 : ℚ) * (219 * 2 ^ n) + 16 * 2 ^ n = 235 * 2 ^ n) ∧
    ((-1 / 2 : ℚ) * (224 * 2 ^ n) + 128 * 2 ^ n = 16 * 2 ^ n) ∧
    ((1 / 2 : ℚ) * (224 * 2 ^ n) + 128 * 2 ^ n = 240 * 2 ^ n) ∧
    ((240 : ℚ) * 2 ^ n ≤ 256 * 2 ^ n - 1) := by
  have : (1 : ℚ) ≤ 2 ^ n := one_le_pow₀ (by norm_num)
  refine ⟨by ring, by ring, by ring, by ring, by linarith⟩

/-- Full range at `b` bits, `top = 2^b − 1`: a difference of `½` lands half a
    code past the top, so the clamp holds pure red and blue there, half a step
    from exact. `−½` lands on `½`, inside. -/
theorem full_codes (k : ℚ) :
    (1 / 2 * (256 * k - 1) + 128 * k = (256 * k - 1) + 1 / 2) ∧
    (-1 / 2 * (256 * k - 1) + 128 * k = 1 / 2) := by
  constructor <;> ring

end PixlRGB.Yuv
