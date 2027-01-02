import Mathlib

/-!
# The camera makers' log curves (`src/color/camera_log.rs`)

`Shape` over ℝ: `y = c·log₂(a·x + b) + d` above `cut`, and a toe at and below
it: a line, a square (Apple Log), or a line that hands over to the logarithm
mirrored (Canon Log 3). Each piece inverts, and the curve as a whole does
where the logarithm leaves the cut no lower than the toe reaches it (the
published constants meet there to their last printed digit).
-/

namespace PixlRGB.Camera

open Real

noncomputable def logPart (a b c d x : ℝ) : ℝ := c * logb 2 (a * x + b) + d
noncomputable def logBack (a b c d y : ℝ) : ℝ := ((2 : ℝ) ^ ((y - d) / c) - b) / a

theorem logBack_logPart {a b c d x : ℝ} (ha : a ≠ 0) (hc : c ≠ 0) (h : 0 < a * x + b) :
    logBack a b c d (logPart a b c d x) = x := by
  have e : (c * logb 2 (a * x + b) + d - d) / c = logb 2 (a * x + b) := by
    rw [add_sub_cancel_right, mul_div_cancel_left₀ _ hc]
  unfold logBack logPart
  rw [e, Real.rpow_logb (by norm_num) (by norm_num) h, add_sub_cancel_right,
    mul_div_cancel_left₀ _ ha]

/-- The straight toe. -/
theorem line_inverts {e f x : ℝ} (he : e ≠ 0) : (e * x + f - f) / e = x := by
  rw [add_sub_cancel_right, mul_div_cancel_left₀ _ he]

/-- The square toe, above its zero (below it the curve records 0). -/
theorem square_inverts {k zero x : ℝ} (hk : 0 < k) (h : zero ≤ x) :
    √(k * (x - zero) ^ 2 / k) + zero = x := by
  rw [mul_div_cancel_left₀ _ hk.ne', Real.sqrt_sq (sub_nonneg.mpr h), sub_add_cancel]

/-- The mirrored logarithm, `y = d − c·log₂(b − a·x)`. -/
theorem mirror_inverts {a b c d x : ℝ} (ha : a ≠ 0) (hc : c ≠ 0) (h : 0 < b - a * x) :
    (b - (2 : ℝ) ^ ((d - (d - c * logb 2 (b - a * x))) / c)) / a = x := by
  rw [sub_sub_cancel, mul_div_cancel_left₀ _ hc,
    Real.rpow_logb (by norm_num) (by norm_num) h, sub_sub_cancel, mul_div_cancel_left₀ _ ha]

/-- **The whole curve inverts**: a toe that `back` undoes and that stays at or
below `join` up to the cut, and a logarithm above `join` past it. -/
theorem split_inverts (toe log toeBack logBack' : ℝ → ℝ) {cut join x : ℝ}
    (hlow : x ≤ cut → toe x ≤ join ∧ toeBack (toe x) = x)
    (hhigh : cut < x → join < log x ∧ logBack' (log x) = x) :
    (fun y => if join < y then logBack' y else toeBack y)
      (if cut < x then log x else toe x) = x := by
  by_cases h : cut < x
  · obtain ⟨above, back⟩ := hhigh h
    simp [h, above, back]
  · obtain ⟨below, back⟩ := hlow (not_lt.mp h)
    simp [h, not_lt.mpr below, back]

end PixlRGB.Camera
