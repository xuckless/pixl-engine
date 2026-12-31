import Mathlib
import PixlRGB.Spec

/-! # The visible range's own hull (the locus) and the README's area shares -/

namespace PixlRGB

set_option maxRecDepth 8000
set_option maxHeartbeats 0

def chrom (r : ℚ × ℚ × ℚ) : Xy := (r.1 / (r.1 + r.2.1 + r.2.2), r.2.1 / (r.1 + r.2.1 + r.2.2))

/-- Each hull vertex is the chromaticity of a row (cross-multiplied, no division). -/
theorem locus_vertices : ∀ p ∈ locusHull, ∃ r ∈ cmf,
    r.1 = p.1 * (r.1 + r.2.1 + r.2.2) ∧ r.2.1 = p.2 * (r.1 + r.2.1 + r.2.2) := by decide +kernel

def LV (i : ℕ) : Xy := locusHull.getD (i % locusHull.length) (0, 0)

/-- Edge i's test on a row, homogeneous: S · cross(a, b, chrom r) = L_i(x̄, ȳ, z̄). -/
def Lrow (f : Aff) (r : ℚ × ℚ × ℚ) : ℚ := f.1 * r.1 + f.2.1 * r.2.1 + f.2.2 * (r.1 + r.2.1 + r.2.2)

theorem Lrow_eq (a b : Xy) (r : ℚ × ℚ × ℚ) (hS : 0 < r.1 + r.2.1 + r.2.2) :
    cross a b (chrom r) = Lrow (crossAff a b) r / (r.1 + r.2.1 + r.2.2) := by
  simp only [cross, chrom, Lrow, crossAff]; field_simp; ring

theorem cmf_sum_pos : ∀ r ∈ cmf, 0 < r.1 + r.2.1 + r.2.2 := by decide +kernel

/-- The hull's edges as affine forms, each (vertex, next vertex). -/
def locusEdges : List Aff := (locusHull.zip (locusHull.rotate 1)).map fun ab => crossAff ab.1 ab.2

theorem rows0 : ∀ r ∈ cmf0, ∀ f ∈ locusEdges, 0 ≤ Lrow f r := by decide +kernel

theorem rows1 : ∀ r ∈ cmf1, ∀ f ∈ locusEdges, 0 ≤ Lrow f r := by decide +kernel

theorem rows2 : ∀ r ∈ cmf2, ∀ f ∈ locusEdges, 0 ≤ Lrow f r := by decide +kernel

theorem rows3 : ∀ r ∈ cmf3, ∀ f ∈ locusEdges, 0 ≤ Lrow f r := by decide +kernel

theorem rows4 : ∀ r ∈ cmf4, ∀ f ∈ locusEdges, 0 ≤ Lrow f r := by decide +kernel

theorem rows5 : ∀ r ∈ cmf5, ∀ f ∈ locusEdges, 0 ≤ Lrow f r := by decide +kernel

theorem rows6 : ∀ r ∈ cmf6, ∀ f ∈ locusEdges, 0 ≤ Lrow f r := by decide +kernel

theorem rows7 : ∀ r ∈ cmf7, ∀ f ∈ locusEdges, 0 ≤ Lrow f r := by decide +kernel

theorem rows8 : ∀ r ∈ cmf8, ∀ f ∈ locusEdges, 0 ≤ Lrow f r := by decide +kernel

theorem rows9 : ∀ r ∈ cmf9, ∀ f ∈ locusEdges, 0 ≤ Lrow f r := by decide +kernel

theorem rows10 : ∀ r ∈ cmf10, ∀ f ∈ locusEdges, 0 ≤ Lrow f r := by decide +kernel

theorem rows11 : ∀ r ∈ cmf11, ∀ f ∈ locusEdges, 0 ≤ Lrow f r := by decide +kernel

/-- Every row's chromaticity is on the inner side of every hull edge (checked a
    chunk of the table per declaration, to bound the kernel's memory). -/
theorem locus_holds_every_row : ∀ r ∈ cmf, ∀ f ∈ locusEdges, 0 ≤ Lrow f r := by
  intro r hr
  simp only [cmf, List.mem_append, or_assoc] at hr
  rcases hr with h | h | h | h | h | h | h | h | h | h | h | h
  · exact rows0 r h
  · exact rows1 r h
  · exact rows2 r h
  · exact rows3 r h
  · exact rows4 r h
  · exact rows5 r h
  · exact rows6 r h
  · exact rows7 r h
  · exact rows8 r h
  · exact rows9 r h
  · exact rows10 r h
  · exact rows11 r h

/-- "6.17% in u′v′ (27.2% in xy) is not a colour": the triangle less the visible
    range (the locus's hull) is 6.166% of it in u′v′ and 27.204% in xy. -/
theorem not_a_colour_share :
    (6165 / 100000 : ℚ) < 1 - area (locusHull.map uv) / area (triangle.map uv) ∧
    1 - area (locusHull.map uv) / area (triangle.map uv) < 6167 / 100000 ∧
    (27203 / 100000 : ℚ) < 1 - area locusHull / area triangle ∧
    1 - area locusHull / area triangle < 27204 / 100000 := by decide +kernel

end PixlRGB
