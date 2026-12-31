import Mathlib
import PixlRGB.Guard

/-!
# The Rec.2020 quick accept under rounding

Guard::in_rec2020 evaluates the Rec.2020 channels r̃ in f64 and accepts when
every one is ≥ 0. Then the true channels satisfy r_j ≥ −C·Σ|r| for the C that
numeric/quick_accept.g proves with Gappa. For any C ≤ 10⁻¹⁴, every such
pixel is a colour by the guard's own definition: Y > 0, S > 0, and each edge's
signed distance at least −GUARD_TOLERANCE_XY (10⁻⁵). That is, cross/len ≥ −10⁻⁵,
written L_i ≥ −10⁻⁵ · lenLo_i · S with lenLo_i = max(|Δx|, |Δy|) ≤ len_i.
-/

namespace PixlRGB

open Matrix

set_option maxRecDepth 8000

def tol : ℚ := 1 / 100000
def cMax : ℚ := 1 / 100000000000000

def edgeLenLo (i : ℕ) : ℚ := max |(V (i + 1)).1 - (V i).1| |(V (i + 1)).2 - (V i).2|

def colS (j : Fin 3) : ℚ := M2020 0 j + M2020 1 j + M2020 2 j
def sMin : ℚ := min (colS 0) (min (colS 1) (colS 2))
def sSum : ℚ := colS 0 + colS 1 + colS 2
def yMin : ℚ := min (M2020 1 0) (min (M2020 1 1) (M2020 1 2))
def ySum : ℚ := M2020 1 0 + M2020 1 1 + M2020 1 2
def aSum (i : ℕ) : ℚ := L (edgeAff i) (primCol 0) + L (edgeAff i) (primCol 1) + L (edgeAff i) (primCol 2)

/-- The margins, edge by edge, decided in ℚ. -/
theorem qa_margin : ∀ i < 152, cMax * aSum i ≤ tol * edgeLenLo i * (sMin - 2 * cMax * sSum) := by
  decide +kernel

theorem qa_S : 0 < sMin - 2 * cMax * sSum := by decide +kernel
theorem qa_Y : 0 < yMin - 2 * cMax * ySum := by decide +kernel
theorem sMin_le : ∀ j, sMin ≤ colS j := by decide +kernel
theorem yMin_le : ∀ j, yMin ≤ M2020 1 j := by decide +kernel

/-- From r_j ≥ −C R (R = Σ|r|): r_j ≥ |r_j| − 2 C R. -/
theorem near_abs {x C R : ℝ} (hC : 0 ≤ C) (hR : 0 ≤ R) (hx : -(C * R) ≤ x) :
    |x| - 2 * (C * R) ≤ x := by
  rcases le_or_gt 0 x with h | h
  · rw [abs_of_nonneg h]; nlinarith [mul_nonneg hC hR]
  · rw [abs_of_neg h]; linarith

/-- A weighted sum with weights w_j > 0 is at least R·(min w − 2C·Σw). -/
theorem weighted_lower (r w : Fin 3 → ℝ) (wmin : ℝ) (C : ℝ) (hC : 0 ≤ C)
    (hw : ∀ j, wmin ≤ w j) (hwp : ∀ j, 0 ≤ w j)
    (hr : ∀ j, -(C * (|r 0| + |r 1| + |r 2|)) ≤ r j) :
    (|r 0| + |r 1| + |r 2|) * (wmin - 2 * C * (w 0 + w 1 + w 2)) ≤
      r 0 * w 0 + r 1 * w 1 + r 2 * w 2 := by
  set R := |r 0| + |r 1| + |r 2|
  have hR : 0 ≤ R := by positivity
  have h := fun j => near_abs hC hR (hr j)
  have e0 := mul_le_mul_of_nonneg_right (h 0) (hwp 0)
  have e1 := mul_le_mul_of_nonneg_right (h 1) (hwp 1)
  have e2 := mul_le_mul_of_nonneg_right (h 2) (hwp 2)
  have m0 := mul_le_mul_of_nonneg_left (hw 0) (abs_nonneg (r 0))
  have m1 := mul_le_mul_of_nonneg_left (hw 1) (abs_nonneg (r 1))
  have m2 := mul_le_mul_of_nonneg_left (hw 2) (abs_nonneg (r 2))
  nlinarith

/-- **The quick accept under rounding is sound**: true Rec.2020 channels no lower
    than −C·Σ|r|, C ≤ 10⁻¹⁴, r ≠ 0 ⇒ Y > 0, S > 0, and every edge's test passes
    with the guard's tolerance. -/
theorem quick_accept_with_slack (r : Fin 3 → ℝ) (C : ℝ) (hC0 : 0 ≤ C) (hC : C ≤ cMax)
    (hr : ∀ j, -(C * (|r 0| + |r 1| + |r 2|)) ≤ r j) (hne : ∃ j, r j ≠ 0) :
    let v := M2020R *ᵥ r
    0 < v 1 ∧ 0 < v 0 + v 1 + v 2 ∧
      ∀ i < 152, -((tol : ℝ) * edgeLenLo i * (v 0 + v 1 + v 2)) ≤ LR (edgeAff i) v := by
  intro v
  set R := |r 0| + |r 1| + |r 2| with hRdef
  have hRpos : 0 < R := by
    obtain ⟨j, hj⟩ := hne
    have : 0 < |r j| := abs_pos.mpr hj
    have hle : |r j| ≤ R := by
      fin_cases j <;> simp [hRdef] <;> linarith [abs_nonneg (r 0), abs_nonneg (r 1), abs_nonneg (r 2)]
    linarith
  have hCq : (C : ℝ) ≤ (cMax : ℝ) := hC
  have hv : ∀ k, v k = r 0 * (M2020 k 0 : ℝ) + r 1 * (M2020 k 1 : ℝ) + r 2 * (M2020 k 2 : ℝ) := by
    intro k; simp only [v, M2020R, mulVec, dotProduct, Fin.sum_univ_three, Matrix.map_apply]; ring
  -- S
  have hSsum : v 0 + v 1 + v 2 = r 0 * (colS 0 : ℝ) + r 1 * (colS 1 : ℝ) + r 2 * (colS 2 : ℝ) := by
    rw [hv, hv, hv]; simp only [colS]; push_cast; ring
  have hSlow : R * ((sMin : ℝ) - 2 * C * ((colS 0 : ℝ) + colS 1 + colS 2)) ≤ v 0 + v 1 + v 2 := by
    rw [hSsum]
    have hs0 : (0 : ℝ) ≤ (sMin : ℝ) := by exact_mod_cast (by decide +kernel : (0 : ℚ) ≤ sMin)
    exact weighted_lower r (fun j => (colS j : ℝ)) sMin C hC0
      (fun j => (by exact_mod_cast sMin_le j : (sMin : ℝ) ≤ (colS j : ℝ)))
      (fun j => le_trans hs0 (by exact_mod_cast sMin_le j : (sMin : ℝ) ≤ (colS j : ℝ))) hr
  have hSpos' : (0 : ℝ) < (sMin : ℝ) - 2 * C * ((colS 0 : ℝ) + colS 1 + colS 2) := by
    have h1 : (0 : ℝ) < (sMin : ℝ) - 2 * cMax * sSum := by exact_mod_cast qa_S
    have h2 : (0 : ℝ) ≤ (sSum : ℝ) := by exact_mod_cast (by decide +kernel : (0 : ℚ) ≤ sSum)
    have : ((colS 0 : ℝ) + colS 1 + colS 2) = sSum := by simp only [sSum]; push_cast; ring
    rw [this]; nlinarith
  have hS : 0 < v 0 + v 1 + v 2 := lt_of_lt_of_le (mul_pos hRpos hSpos') hSlow
  -- Y
  have hYlow : R * ((yMin : ℝ) - 2 * C * ((M2020 1 0 : ℝ) + M2020 1 1 + M2020 1 2)) ≤ v 1 := by
    rw [hv]
    exact weighted_lower r (fun j => (M2020 1 j : ℝ)) yMin C hC0
      (fun j => (by exact_mod_cast yMin_le j : (yMin : ℝ) ≤ (M2020 1 j : ℝ)))
      (fun j => (by exact_mod_cast (rec2020_Y_pos j).le : (0 : ℝ) ≤ (M2020 1 j : ℝ))) hr
  have hYpos' : (0 : ℝ) < (yMin : ℝ) - 2 * C * ((M2020 1 0 : ℝ) + M2020 1 1 + M2020 1 2) := by
    have h1 : (0 : ℝ) < (yMin : ℝ) - 2 * cMax * ySum := by exact_mod_cast qa_Y
    have h2 : (0 : ℝ) ≤ (ySum : ℝ) := by exact_mod_cast (by decide +kernel : (0 : ℚ) ≤ ySum)
    have : ((M2020 1 0 : ℝ) + M2020 1 1 + M2020 1 2) = ySum := by simp only [ySum, Rat.cast_add]
    rw [this]; nlinarith
  have hY : 0 < v 1 := lt_of_lt_of_le (mul_pos hRpos hYpos') hYlow
  refine ⟨hY, hS, fun i hi => ?_⟩
  -- each edge: L ≥ −C R Σa ≥ −tol lenLo S
  have hL : LR (edgeAff i) v = ∑ j, r j * (L (edgeAff i) (primCol j) : ℝ) := LR_mix _ _
  have ha := fun j => (by exact_mod_cast rec2020_prims_inside i hi j :
    (0 : ℝ) ≤ (L (edgeAff i) (primCol j) : ℝ))
  have hLlow : -(C * R * (aSum i : ℝ)) ≤ LR (edgeAff i) v := by
    rw [hL, Fin.sum_univ_three]; simp only [aSum]; push_cast
    have := fun j => mul_le_mul_of_nonneg_right (hr j) (ha j)
    nlinarith [this 0, this 1, this 2]
  have hm := (by exact_mod_cast qa_margin i hi :
    ((cMax * aSum i : ℚ) : ℝ) ≤ ((tol * edgeLenLo i * (sMin - 2 * cMax * sSum) : ℚ) : ℝ))
  push_cast at hm
  have haS : (0 : ℝ) ≤ (aSum i : ℝ) := by simp only [aSum]; push_cast; linarith [ha 0, ha 1, ha 2]
  have hlen : (0 : ℝ) ≤ (edgeLenLo i : ℝ) := by
    have : (0 : ℚ) ≤ edgeLenLo i := le_trans (abs_nonneg _) (le_max_left _ _)
    exact_mod_cast this
  have htol : (0 : ℝ) ≤ (tol : ℝ) := by norm_num [tol]
  have hsS : ((colS 0 : ℝ) + colS 1 + colS 2) = sSum := by simp only [sSum]; push_cast; ring
  rw [hsS] at hSlow hSpos'
  -- C R Σa ≤ cMax R Σa ≤ R tol lenLo (sMin − 2 cMax sSum) ≤ tol lenLo · R(sMin − 2 C sSum) ≤ tol lenLo S
  have hsS0 : (0 : ℝ) ≤ (sSum : ℝ) := by exact_mod_cast (by decide +kernel : (0 : ℚ) ≤ sSum)
  have step1 : C * R * (aSum i : ℝ) ≤ cMax * R * aSum i :=
    mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right hCq hRpos.le) haS
  have step2 : (cMax : ℝ) * R * aSum i ≤ R * (tol * edgeLenLo i * (sMin - 2 * cMax * sSum)) := by
    nlinarith [mul_le_mul_of_nonneg_left hm hRpos.le]
  have step3 : R * ((tol : ℝ) * edgeLenLo i * (sMin - 2 * cMax * sSum))
      ≤ tol * edgeLenLo i * (R * (sMin - 2 * C * sSum)) := by
    have : (sMin : ℝ) - 2 * cMax * sSum ≤ sMin - 2 * C * sSum := by nlinarith
    have hk : (0 : ℝ) ≤ tol * edgeLenLo i := mul_nonneg htol hlen
    nlinarith [mul_le_mul_of_nonneg_left this (mul_nonneg hk hRpos.le)]
  have step4 : (tol : ℝ) * edgeLenLo i * (R * (sMin - 2 * C * sSum))
      ≤ tol * edgeLenLo i * (v 0 + v 1 + v 2) :=
    mul_le_mul_of_nonneg_left hSlow (mul_nonneg htol hlen)
  linarith

end PixlRGB
