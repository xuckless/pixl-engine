import Mathlib
import PixlRGB.Space
import PixlRGB.GuardCert

/-!
# The guard's geometry (pixlrgb::Guard), in exact arithmetic

* The visible range is a strictly convex counter-clockwise polygon with y > 0,
  and D65 is strictly inside it.
* Both quick accepts are sound: a pixel inside the inner polygon (every eighth
  vertex) or inside Rec.2020 is inside every edge of the range: no tolerance
  needed.
* Moving to (X/Y, Z/Y) keeps every edge test, with the sign reversed, so the
  pull's polygon is convex there too and landing on its edge is landing on the
  range's edge.
* The pull's exit: along the ray from white, the inside is exactly [0, k*],
  with k* the least positive "along" over every edge line. This is the
  device's algorithm and, since this pass, the CPU's.
-/

namespace PixlRGB

open Matrix

set_option maxRecDepth 8000

def V (i : ℕ) : Xy := visibleRange.getD (i % 152) (0, 0)

/-- cross(a, b, p) = (b − a) × (p − a), pixlrgb::cross. -/
def cross (a b p : Xy) : ℚ := (b.1 - a.1) * (p.2 - a.2) - (b.2 - a.2) * (p.1 - a.1)

theorem range_length : visibleRange.length = 152 := by decide +kernel

/-- Strictly convex, counter-clockwise: every turn is to the left. -/
theorem range_convex : ∀ i < 152, 0 < cross (V i) (V (i + 1)) (V (i + 2)) := by decide +kernel

theorem range_y_pos : ∀ p ∈ visibleRange, 0 < p.2 := by decide +kernel

theorem white_strictly_inside : ∀ i < 152, 0 < cross (V i) (V (i + 1)) d65 := by decide +kernel

/-! ## Affine forms: cross(a, b, ·) as A x + B y + K -/

abbrev Aff := ℚ × ℚ × ℚ

def crossAff (a b : Xy) : Aff := (-(b.2 - a.2), b.1 - a.1, -(b.1 - a.1) * a.2 + (b.2 - a.2) * a.1)

noncomputable def evalR (f : Aff) (p : ℝ × ℝ) : ℝ := (f.1 : ℝ) * p.1 + (f.2.1 : ℝ) * p.2 + (f.2.2 : ℝ)

theorem evalR_cross (a b p : Xy) :
    evalR (crossAff a b) ((p.1 : ℝ), (p.2 : ℝ)) = (cross a b p : ℝ) := by
  simp only [evalR, crossAff, cross]; push_cast; ring

def edgeAff (i : ℕ) : Aff := crossAff (V i) (V (i + 1))

/-! ## The inner polygon's quick accept -/

def corner (j : ℕ) : Xy := V (8 * (j % 19))
def innerAff (j : ℕ) : Aff := crossAff (corner j) (corner (j + 1))

/-- The certificate for edge i holds: λ₁, λ₂ ≥ 0 and
    edge i = λ₁ · inner(j − 1) + λ₂ · inner j + ν with ν ≥ 0. -/
def CertOK (i : ℕ) : Prop :=
  let c := innerCert.getD i (0, 0, 0)
  let e := edgeAff i
  let f1 := innerAff (c.1 + 18)
  let f2 := innerAff c.1
  0 ≤ c.2.1 ∧ 0 ≤ c.2.2 ∧ e.1 = c.2.1 * f1.1 + c.2.2 * f2.1 ∧
    e.2.1 = c.2.1 * f1.2.1 + c.2.2 * f2.2.1 ∧ 0 ≤ e.2.2 - c.2.1 * f1.2.2 - c.2.2 * f2.2.2

instance (i : ℕ) : Decidable (CertOK i) := by unfold CertOK; infer_instance

theorem certs : ∀ i < 152, CertOK i := by decide +kernel

theorem affine_cert {e f1 f2 : Aff} {l1 l2 : ℚ} (hl1 : 0 ≤ l1) (hl2 : 0 ≤ l2)
    (h1 : e.1 = l1 * f1.1 + l2 * f2.1) (h2 : e.2.1 = l1 * f1.2.1 + l2 * f2.2.1)
    (h3 : 0 ≤ e.2.2 - l1 * f1.2.2 - l2 * f2.2.2) (p : ℝ × ℝ)
    (hp1 : 0 ≤ evalR f1 p) (hp2 : 0 ≤ evalR f2 p) : 0 ≤ evalR e p := by
  have key : evalR e p = l1 * evalR f1 p + l2 * evalR f2 p
      + ((e.2.2 - l1 * f1.2.2 - l2 * f2.2.2 : ℚ) : ℝ) := by
    simp only [evalR]; rw [h1, h2]; push_cast; ring
  have a : (0 : ℝ) ≤ l1 := by exact_mod_cast hl1
  have b : (0 : ℝ) ≤ l2 := by exact_mod_cast hl2
  have c : (0 : ℝ) ≤ ((e.2.2 - l1 * f1.2.2 - l2 * f2.2.2 : ℚ) : ℝ) := by exact_mod_cast h3
  rw [key]; nlinarith [mul_nonneg a hp1, mul_nonneg b hp2]

/-- **The inner quick accept is sound**: any real point on the inner side of all
    19 inner edges is on the inner side of all 152 edges of the range. -/
theorem inner_accept_sound (p : ℝ × ℝ) (h : ∀ j, 0 ≤ evalR (innerAff j) p) :
    ∀ i < 152, 0 ≤ evalR (edgeAff i) p := by
  intro i hi
  obtain ⟨hl1, hl2, h1, h2, h3⟩ := certs i hi
  exact affine_cert hl1 hl2 h1 h2 h3 p (h _) (h _)

/-! ## Rec.2020's quick accept

On XYZ with S = X + Y + Z > 0, cross_i(X/S, Y/S) = L_i(X, Y, Z)/S with
L_i = A X + B Y + K S, linear. Rec.2020's primaries are vertices of the range,
so every L_i is ≥ 0 at each, hence at every non-negative mix. -/

def L (f : Aff) (v : Fin 3 → ℚ) : ℚ := f.1 * v 0 + f.2.1 * v 1 + f.2.2 * (v 0 + v 1 + v 2)

def M2020 : M3 := rgbToXyz rec2020

def primCol (j : Fin 3) : Fin 3 → ℚ := fun r => M2020 r j

theorem rec2020_prims_inside : ∀ i < 152, ∀ j, 0 ≤ L (edgeAff i) (primCol j) := by decide +kernel

theorem rec2020_Y_pos : ∀ j, 0 < M2020 1 j := by decide +kernel
theorem rec2020_S_pos : ∀ j, 0 < M2020 0 j + M2020 1 j + M2020 2 j := by decide +kernel

noncomputable def LR (f : Aff) (v : Fin 3 → ℝ) : ℝ :=
  (f.1 : ℝ) * v 0 + (f.2.1 : ℝ) * v 1 + (f.2.2 : ℝ) * (v 0 + v 1 + v 2)

noncomputable def M2020R : Matrix (Fin 3) (Fin 3) ℝ := M2020.map (Rat.cast : ℚ → ℝ)

theorem LR_mix (f : Aff) (r : Fin 3 → ℝ) :
    LR f (M2020R *ᵥ r) = ∑ j, r j * (L f (primCol j) : ℝ) := by
  simp only [LR, L, primCol, M2020R, mulVec, dotProduct, Fin.sum_univ_three, Matrix.map_apply]
  push_cast; ring

/-- **The Rec.2020 quick accept is sound**: a pixel whose Rec.2020 channels are
    all ≥ 0 (and not all 0) has Y > 0, S > 0 and is on the inner side of every
    edge of the range, exactly. -/
theorem rec2020_accept_sound (r : Fin 3 → ℝ) (hr : ∀ j, 0 ≤ r j) (hne : ∃ j, 0 < r j) :
    0 < (M2020R *ᵥ r) 1 ∧ 0 < (M2020R *ᵥ r) 0 + (M2020R *ᵥ r) 1 + (M2020R *ᵥ r) 2 ∧
    ∀ i < 152, 0 ≤ evalR (edgeAff i)
      ((M2020R *ᵥ r) 0 / ((M2020R *ᵥ r) 0 + (M2020R *ᵥ r) 1 + (M2020R *ᵥ r) 2),
       (M2020R *ᵥ r) 1 / ((M2020R *ᵥ r) 0 + (M2020R *ᵥ r) 1 + (M2020R *ᵥ r) 2)) := by
  obtain ⟨j0, hj0⟩ := hne
  have hY : 0 < (M2020R *ᵥ r) 1 := by
    simp only [M2020R, mulVec, dotProduct, Fin.sum_univ_three, Matrix.map_apply]
    have h := fun j => (by exact_mod_cast rec2020_Y_pos j : (0 : ℝ) < (M2020 1 j : ℝ))
    have := Finset.sum_pos' (s := Finset.univ) (f := fun j => (M2020 1 j : ℝ) * r j)
      (fun j _ => mul_nonneg (h j).le (hr j)) ⟨j0, Finset.mem_univ _, mul_pos (h j0) hj0⟩
    simpa [Fin.sum_univ_three] using this
  have hS : 0 < (M2020R *ᵥ r) 0 + (M2020R *ᵥ r) 1 + (M2020R *ᵥ r) 2 := by
    simp only [M2020R, mulVec, dotProduct, Fin.sum_univ_three, Matrix.map_apply]
    have h := fun j => (by exact_mod_cast rec2020_S_pos j :
      (0 : ℝ) < ((M2020 0 j + M2020 1 j + M2020 2 j : ℚ) : ℝ))
    have := Finset.sum_pos' (s := Finset.univ)
      (f := fun j => ((M2020 0 j + M2020 1 j + M2020 2 j : ℚ) : ℝ) * r j)
      (fun j _ => mul_nonneg (h j).le (hr j)) ⟨j0, Finset.mem_univ _, mul_pos (h j0) hj0⟩
    simp only [Fin.sum_univ_three] at this; push_cast at this; linarith
  refine ⟨hY, hS, fun i hi => ?_⟩
  have hL : 0 ≤ LR (edgeAff i) (M2020R *ᵥ r) := by
    rw [LR_mix]
    exact Finset.sum_nonneg fun j _ =>
      mul_nonneg (hr j) (by exact_mod_cast rec2020_prims_inside i hi j)
  have e : evalR (edgeAff i)
      ((M2020R *ᵥ r) 0 / ((M2020R *ᵥ r) 0 + (M2020R *ᵥ r) 1 + (M2020R *ᵥ r) 2),
       (M2020R *ᵥ r) 1 / ((M2020R *ᵥ r) 0 + (M2020R *ᵥ r) 1 + (M2020R *ᵥ r) 2))
      = LR (edgeAff i) (M2020R *ᵥ r) / ((M2020R *ᵥ r) 0 + (M2020R *ᵥ r) 1 + (M2020R *ᵥ r) 2) := by
    simp only [evalR, LR]; field_simp
  rw [e]; exact div_nonneg hL hS.le

/-! ## From xy to (X/Y, Z/Y): the pull's coordinates -/

/-- (x, y) ↦ (x/y, (1 − x − y)/y), Guard::new's ac. -/
noncomputable def ac (p : ℝ × ℝ) : ℝ × ℝ := (p.1 / p.2, (1 - p.1 - p.2) / p.2)

noncomputable def crossR (a b p : ℝ × ℝ) : ℝ := (b.1 - a.1) * (p.2 - a.2) - (b.2 - a.2) * (p.1 - a.1)

/-- Every edge test survives the move with its sign reversed: the map is a
    projective map of determinant −1, and y > 0 on the whole range. So the range
    is convex in (X/Y, Z/Y) too, white stays inside, and a point on an edge there
    is on the same edge in xy. -/
theorem cross_ac (a b p : ℝ × ℝ) (ha : 0 < a.2) (hb : 0 < b.2) (hp : 0 < p.2) :
    crossR (ac a) (ac b) (ac p) = -crossR a b p / (a.2 * b.2 * p.2) := by
  simp only [crossR, ac]; field_simp; ring

/-! ## The pull's exit along the ray from white

Each edge line, on the ray w + k·d, is f₀ + k·g with f₀ > 0 at white. -/

section Exit
variable {ι : Type*} (s : Finset ι) (f0 g : ι → ℝ)

/-- For k ≥ 0 the ray point is inside iff k is at most every positive "along". -/
theorem inside_iff (hw : ∀ i ∈ s, 0 < f0 i) {k : ℝ} (hk : 0 ≤ k) :
    (∀ i ∈ s, 0 ≤ f0 i + k * g i) ↔ (∀ i ∈ s, g i < 0 → k ≤ f0 i / -g i) := by
  constructor
  · intro h i hi hg
    rw [le_div_iff₀ (by linarith)]; linarith [h i hi]
  · intro h i hi
    by_cases hg : g i < 0
    · have := h i hi hg
      rw [le_div_iff₀ (by linarith)] at this; linarith
    · push Not at hg; nlinarith [hw i hi]

/-- The code's "along" (aw × e)/(d × e) is f₀/(−g): positive exactly on the lines
    the ray is heading out through. -/
theorem along_pos_iff {i : ι} (hw : 0 < f0 i) (hg : g i ≠ 0) : 0 < f0 i / -g i ↔ g i < 0 := by
  constructor
  · intro h; by_contra hc; push Not at hc
    have : -g i < 0 := by have := lt_of_le_of_ne hc (Ne.symm hg); linarith
    exact absurd h (not_lt.mpr (div_nonpos_of_nonneg_of_nonpos hw.le this.le))
  · intro h; exact div_pos hw (by linarith)

/-- So the least positive along, k*, is on the boundary: inside at k*, outside
    beyond it. -/
theorem exit_is_boundary (hw : ∀ i ∈ s, 0 < f0 i) {kstar : ℝ} (hk0 : 0 ≤ kstar)
    (hmin : ∀ i ∈ s, g i < 0 → kstar ≤ f0 i / -g i)
    (hatt : ∃ i ∈ s, g i < 0 ∧ kstar = f0 i / -g i) :
    (∀ i ∈ s, 0 ≤ f0 i + kstar * g i) ∧ ∀ k > kstar, ¬ ∀ i ∈ s, 0 ≤ f0 i + k * g i := by
  refine ⟨(inside_iff s f0 g hw hk0).mpr hmin, fun k hk hin => ?_⟩
  obtain ⟨i, hi, hg, he⟩ := hatt
  have := (inside_iff s f0 g hw (le_trans hk0 hk.le)).mp hin i hi hg
  linarith
end Exit

/-- The pull keeps Y and lands on the line from white through the pixel's
    chromaticity, between them (0 < k ≤ 1). -/
theorem pull_on_line (w p : ℝ × ℝ) (Y k : ℝ) :
    let X' := Y * (w.1 + k * (p.1 - w.1))
    let Z' := Y * (w.2 + k * (p.2 - w.2))
    (X', Y, Z').2.1 = Y ∧ (w.1 + k * (p.1 - w.1), w.2 + k * (p.2 - w.2)) - w = k • (p - w) := by
  refine ⟨rfl, ?_⟩
  ext <;> simp [smul_eq_mul]

end PixlRGB
