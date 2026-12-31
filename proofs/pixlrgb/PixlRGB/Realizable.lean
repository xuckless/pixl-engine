import Mathlib
import PixlRGB.Space

/-!
# Every real colour is positive in PixlRGB; its primaries are not colours

A light is a spectrum S ≥ 0; its XYZ is the sum of S λ · cmf λ over the CIE 1931 2°
table at 1 nm (360–830 nm), which is how the CIE defines the tristimulus values.
-/

namespace PixlRGB

open Matrix

set_option maxRecDepth 8000

/-- The table's row i as a vector (x̄, ȳ, z̄). -/
def cmfQ (i : Fin 471) : Fin 3 → ℚ :=
  let r := cmf.getD i (0, 0, 0)
  ![r.1, r.2.1, r.2.2]

theorem cmf_length : cmf.length = 471 := by decide +kernel

/-- Every colour-matching value in the table is ≥ 0. -/
theorem cmf_list_nonneg : ∀ r ∈ cmf, 0 ≤ r.1 ∧ 0 ≤ r.2.1 ∧ 0 ≤ r.2.2 := by decide +kernel

/-- Every spectral colour (each row of the table) has all three PixlRGB
    coordinates strictly positive (the least is 3.2·10⁻¹⁰, at 800 nm). -/
theorem cmf_list_inside : ∀ r ∈ cmf, ∀ j, 0 < (MinvLit *ᵥ ![r.1, r.2.1, r.2.2]) j := by
  decide +kernel

theorem cmfQ_mem (i : Fin 471) : cmf.getD i (0, 0, 0) ∈ cmf := by
  have hi : (i : ℕ) < cmf.length := by rw [cmf_length]; exact i.isLt
  rw [List.getD_eq_getElem _ _ hi]; exact List.getElem_mem hi

theorem cmfQ_nonneg (i : Fin 471) (c : Fin 3) : 0 ≤ cmfQ i c := by
  obtain ⟨h0, h1, h2⟩ := cmf_list_nonneg _ (cmfQ_mem i)
  fin_cases c <;> simpa [cmfQ]

theorem cmfQ_inside (i : Fin 471) (j : Fin 3) : 0 < (MinvLit *ᵥ cmfQ i) j :=
  cmf_list_inside _ (cmfQ_mem i) j

/-! The argument for any table of rows that are non-negative and positive in
PixlRGB; it is applied to the CIE table at the end. -/

section General
variable {n : ℕ} (row : Fin n → Fin 3 → ℚ)

/-- A spectrum's XYZ (real-valued) under the table row. -/
noncomputable def xyzOf (S : Fin n → ℝ) : Fin 3 → ℝ :=
  ∑ i, S i • (fun c => (row i c : ℝ))

/-- XYZ → linear PixlRGB, over ℝ. -/
noncomputable def MinvR : Matrix (Fin 3) (Fin 3) ℝ := MinvLit.map (Rat.cast : ℚ → ℝ)

variable {row}

theorem xyz_nonneg (hrow : ∀ i c, 0 ≤ row i c) (S : Fin n → ℝ) (hS : ∀ i, 0 ≤ S i)
    (c : Fin 3) : 0 ≤ xyzOf row S c := by
  simp only [xyzOf, Finset.sum_apply, Pi.smul_apply, smul_eq_mul]
  exact Finset.sum_nonneg fun i _ => mul_nonneg (hS i) (by exact_mod_cast hrow i c)

theorem mulVec_row (i : Fin n) (j : Fin 3) :
    (MinvR *ᵥ fun c => (row i c : ℝ)) j = ((MinvLit *ᵥ row i) j : ℝ) := by
  simp [MinvR, mulVec, dotProduct, Fin.sum_univ_three]

theorem pix_nonneg (hin : ∀ i j, 0 < (MinvLit *ᵥ row i) j) (S : Fin n → ℝ)
    (hS : ∀ i, 0 ≤ S i) (j : Fin 3) : 0 ≤ (MinvR *ᵥ xyzOf row S) j := by
  simp only [xyzOf, mulVec_sum, mulVec_smul, Finset.sum_apply, Pi.smul_apply, smul_eq_mul,
    mulVec_row]
  exact Finset.sum_nonneg fun i _ => mul_nonneg (hS i) (by exact_mod_cast (hin i j).le)

theorem pix_pos (hin : ∀ i j, 0 < (MinvLit *ᵥ row i) j) (S : Fin n → ℝ)
    (hS : ∀ i, 0 ≤ S i) (h : ∃ i, 0 < S i) (j : Fin 3) : 0 < (MinvR *ᵥ xyzOf row S) j := by
  simp only [xyzOf, mulVec_sum, mulVec_smul, Finset.sum_apply, Pi.smul_apply, smul_eq_mul,
    mulVec_row]
  obtain ⟨i, hi⟩ := h
  exact Finset.sum_pos' (fun i _ => mul_nonneg (hS i) (by exact_mod_cast (hin i j).le))
    ⟨i, Finset.mem_univ _, mul_pos hi (by exact_mod_cast hin i j)⟩

/-- A real colour's chromaticity has x ≥ 0, y ≥ 0 and x + y ≤ 1 (z ≥ 0). -/
theorem chromaticity_bounds {X Y Z : ℝ} (h0 : 0 ≤ X) (h1 : 0 ≤ Y) (h2 : 0 ≤ Z)
    (hpos : 0 < X + Y + Z) :
    0 ≤ X / (X + Y + Z) ∧ 0 ≤ Y / (X + Y + Z) ∧ X / (X + Y + Z) + Y / (X + Y + Z) ≤ 1 := by
  refine ⟨div_nonneg h0 hpos.le, div_nonneg h1 hpos.le, ?_⟩
  rw [← add_div, div_le_one hpos]; linarith

end General

/-- A chromaticity no light has. -/
def Imaginary (p : Xy) : Prop := p.1 < 0 ∨ p.2 < 0 ∨ 1 < p.1 + p.2

instance (p : Xy) : Decidable (Imaginary p) := by unfold Imaginary; infer_instance

/-- **All three primaries are imaginary**: red has x + y = 1.0004 > 1 (Z < 0),
    green has x < 0, blue has y < 0. -/
theorem primaries_imaginary : ∀ k, Imaginary (pixl k) := by decide +kernel

/-- **Every real colour is non-negative in linear PixlRGB** … -/
theorem real_colour_nonneg (S : Fin 471 → ℝ) (hS : ∀ i, 0 ≤ S i) (j : Fin 3) :
    0 ≤ (MinvR *ᵥ xyzOf cmfQ S) j := pix_nonneg cmfQ_inside S hS j

/-- … and strictly positive in every channel unless it is black. -/
theorem real_colour_pos (S : Fin 471 → ℝ) (hS : ∀ i, 0 ≤ S i) (h : ∃ i, 0 < S i)
    (j : Fin 3) : 0 < (MinvR *ᵥ xyzOf cmfQ S) j := pix_pos cmfQ_inside S hS h j

/-- … and no light has a primary's chromaticity. -/
theorem no_light_is_a_primary (S : Fin 471 → ℝ) (hS : ∀ i, 0 ≤ S i)
    (hpos : 0 < xyzOf cmfQ S 0 + xyzOf cmfQ S 1 + xyzOf cmfQ S 2) (k : Fin 3) :
    (xyzOf cmfQ S 0 / (xyzOf cmfQ S 0 + xyzOf cmfQ S 1 + xyzOf cmfQ S 2),
      xyzOf cmfQ S 1 / (xyzOf cmfQ S 0 + xyzOf cmfQ S 1 + xyzOf cmfQ S 2)) ≠
      (((pixl k).1 : ℝ), ((pixl k).2 : ℝ)) := by
  intro heq
  obtain ⟨hx, hy, hxy⟩ := chromaticity_bounds (xyz_nonneg cmfQ_nonneg S hS 0)
    (xyz_nonneg cmfQ_nonneg S hS 1) (xyz_nonneg cmfQ_nonneg S hS 2) hpos
  simp only [Prod.mk.injEq] at heq
  obtain ⟨h1, h2⟩ := heq
  rw [h1] at hx hxy; rw [h2] at hy hxy
  rcases primaries_imaginary k with h | h | h
  · have : ((pixl k).1 : ℝ) < 0 := by exact_mod_cast h
    linarith
  · have : ((pixl k).2 : ℝ) < 0 := by exact_mod_cast h
    linarith
  · have : (1 : ℝ) < (pixl k).1 + (pixl k).2 := by exact_mod_cast h
    linarith

/-- For contrast, sRGB's primaries are real chromaticities. -/
theorem srgb_real : ∀ i, ¬ Imaginary (srgb i) := by decide +kernel

end PixlRGB
