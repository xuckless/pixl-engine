import Mathlib
import PixlRGB.Space

/-!
# Exports: PixlRGB → sRGB, Display P3, Adobe RGB (1998), Rec.2020

The exact matrices the analytic egress (cms::joined_matrix) and Little CMS
compute, from the same chromaticities, and what each move keeps.
-/

namespace PixlRGB.Export

open Matrix

set_option maxRecDepth 8000

/-- PixlRGB → a target's linear RGB, exactly: XYZ of PixlRGB, then out by the
    target's own matrix. -/
def toT (P : Fin 3 → Xy) : M3 := inv3 (rgbToXyz P) * M
def fromT (P : Fin 3 → Xy) : M3 := Minv * rgbToXyz P

/-- Every entry in (0, 10]: |a − 5| < 5 ... as the decidable shape Spec's `Within` uses. -/
def AllPos (a : M3) : Prop := ∀ i j, |a i j - 5| < 5
instance (a : M3) : Decidable (AllPos a) := by unfold AllPos; infer_instance

theorem AllPos.pos {a : M3} (h : AllPos a) (i j : Fin 3) : 0 < a i j := by
  have := h i j; rw [abs_lt] at this; linarith

/-! ## White goes to white, and the two moves are inverse -/

theorem white_srgb : toT srgb *ᵥ ![1, 1, 1] = ![1, 1, 1] := by decide +kernel
theorem white_p3 : toT p3 *ᵥ ![1, 1, 1] = ![1, 1, 1] := by decide +kernel
theorem white_adobe : toT adobe *ᵥ ![1, 1, 1] = ![1, 1, 1] := by decide +kernel
theorem white_rec2020 : toT rec2020 *ᵥ ![1, 1, 1] = ![1, 1, 1] := by decide +kernel

theorem inverse_srgb : toT srgb * fromT srgb = 1 := by decide +kernel
theorem inverse_p3 : toT p3 * fromT p3 = 1 := by decide +kernel
theorem inverse_adobe : toT adobe * fromT adobe = 1 := by decide +kernel
theorem inverse_rec2020 : toT rec2020 * fromT rec2020 = 1 := by decide +kernel

/-- **Colour is kept**: the target's XYZ of the exported pixel is the PixlRGB
    pixel's XYZ (so luminance too), for every pixel, in gamut or not. -/
theorem xyz_srgb : rgbToXyz srgb * toT srgb = M := by decide +kernel
theorem xyz_p3 : rgbToXyz p3 * toT p3 = M := by decide +kernel
theorem xyz_adobe : rgbToXyz adobe * toT adobe = M := by decide +kernel
theorem xyz_rec2020 : rgbToXyz rec2020 * toT rec2020 = M := by decide +kernel

/-- **Every target colour has a place in PixlRGB**: the way back has only
    positive entries, so a pixel with channels ≥ 0 in the target (any colour it
    can show) lands with channels ≥ 0 in PixlRGB, and nothing is lost on import. -/
theorem from_pos_srgb : AllPos (fromT srgb) := by decide +kernel
theorem from_pos_p3 : AllPos (fromT p3) := by decide +kernel
theorem from_pos_adobe : AllPos (fromT adobe) := by decide +kernel
theorem from_pos_rec2020 : AllPos (fromT rec2020) := by decide +kernel

/-- The way out has negative entries: a PixlRGB colour outside the target comes
    out with a channel below 0, which the export's curve then handles (see the
    README: sRGB and P3 carry it on their linear toe, a pure gamma sends it to 0,
    an integer output clamps it). -/
theorem to_has_negative : toT srgb 0 1 < 0 ∧ toT p3 0 1 < 0 ∧ toT adobe 0 1 < 0 ∧ toT rec2020 0 1 < 0 := by
  decide +kernel

/-! ## Nesting: sRGB ⊂ Display P3; Adobe RGB ⊂ Rec.2020; all ⊂ PixlRGB (Space); P3 ⊄ Rec.2020 -/

/-- sRGB's blue is P3's blue, so two of its P3 coordinates are exactly 0. -/
theorem srgb_in_p3 : ∀ i j, 0 < coords p3 (srgb i) j ∨ coords p3 (srgb i) j = 0 := by decide +kernel
/-- **Display P3's red lies just outside Rec.2020**: its Rec.2020 blue is −0.0017.
    P3's green and blue are inside. So a saturated P3 red exported to SDR Rec.2020
    comes out with blue below 0, which Rec.2020's pure 2.4 gamma sends to 0. -/
theorem p3_red_outside_rec2020 :
    coords rec2020 (p3 0) 2 < -1 / 1000 ∧ -2 / 1000 < coords rec2020 (p3 0) 2 := by decide +kernel
theorem p3_green_blue_in_rec2020 : ∀ i j, 0 < coords rec2020 (p3 (Fin.succ i : Fin 3)) j := by decide +kernel
theorem adobe_in_rec2020 : ∀ i j, 0 < coords rec2020 (adobe i) j := by decide +kernel
theorem adobe_not_in_p3 : coords p3 (adobe 1) 0 < 0 := by decide +kernel
theorem p3_not_in_adobe : coords adobe (p3 0) 1 < 0 := by decide +kernel

/-! ## Little CMS's D50 detour cancels

Each profile stores its colorants adapted to D50 by the same Bradford matrix C;
the join is (C·A)⁻¹(C·B) = A⁻¹B, the D65 → D65 move, for any invertible C. -/

theorem detour_cancels {n : Type*} [Fintype n] [DecidableEq n] {K : Type*} [Field K]
    (C A B : Matrix n n K) (hC : IsUnit C.det) :
    (C * A)⁻¹ * (C * B) = A⁻¹ * B := by
  rw [Matrix.mul_inv_rev, Matrix.mul_assoc, ← Matrix.mul_assoc C⁻¹, Matrix.nonsing_inv_mul C hC,
    Matrix.one_mul]

/-! ## The curves -/

/-- Adobe RGB (1998)'s gamma is the specification's 2 51/256 exactly. -/
theorem adobe_gamma : (563 / 256 : ℚ) = 2 + 51 / 256 := by norm_num

/-- A pure gamma as Little CMS evaluates it (type 1, γ ≠ 1): 0 below 0. -/
noncomputable def gammaCurve (g v : ℝ) : ℝ := if v < 0 then 0 else v ^ g

theorem gammaCurve_monotone {g : ℝ} (hg : 0 < g) : Monotone (gammaCurve g) := by
  intro a b hab
  unfold gammaCurve
  split_ifs with ha hb hb
  · exact le_refl 0
  · exact Real.rpow_nonneg (not_lt.mp hb) g
  · exact absurd (lt_of_le_of_lt hab hb) ha
  · exact Real.rpow_le_rpow (not_lt.mp ha) hab hg.le

theorem gammaCurve_inverse {g : ℝ} (hg : 0 < g) {v : ℝ} (hv : 0 ≤ v) :
    gammaCurve (1 / g) (gammaCurve g v) = v := by
  unfold gammaCurve
  rw [if_neg (not_lt.mpr hv), if_neg (not_lt.mpr (Real.rpow_nonneg hv g)), ← Real.rpow_mul hv]
  field_simp; exact Real.rpow_one v

end PixlRGB.Export
