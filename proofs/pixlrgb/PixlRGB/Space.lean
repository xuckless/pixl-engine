import Mathlib
import PixlRGB.Data

/-!
# PixlRGB: the space itself, in exact arithmetic

The definition is the chromaticities in src/color/pixlrgb.rs (PRIMARIES_XY,
D65_XY), read as the exact decimals they are written as. Every matrix here is
computed from them in ℚ by the same construction as hdr::rgb_to_xyz and
hdr::invert, and every claim is checked by the kernel (decide +kernel), so
nothing is rounded anywhere in this file.
-/

namespace PixlRGB

open Matrix

abbrev Xy := ℚ × ℚ
abbrev M3 := Matrix (Fin 3) (Fin 3) ℚ

def red   : Xy := (0.7360, 0.2644)
def green : Xy := (-0.3256, 1.3204)
def blue  : Xy := (0.1414, -0.0105)
def d65   : Xy := (0.3127, 0.3290)

def pixl : Fin 3 → Xy := ![red, green, blue]
def srgb : Fin 3 → Xy := ![(0.64, 0.33), (0.30, 0.60), (0.15, 0.06)]
def p3   : Fin 3 → Xy := ![(0.680, 0.320), (0.265, 0.690), (0.150, 0.060)]
def adobe : Fin 3 → Xy := ![(0.64, 0.33), (0.21, 0.71), (0.15, 0.06)]
def rec2020 : Fin 3 → Xy := ![(0.708, 0.292), (0.170, 0.797), (0.131, 0.046)]

/-- A chromaticity's XYZ at Y = 1 (hdr::rgb_to_xyz's col). -/
def col (p : Xy) : Fin 3 → ℚ := ![p.1 / p.2, 1, (1 - p.1 - p.2) / p.2]

/-- A chromaticity as XYZ with X + Y + Z = 1. -/
def xyz1 (p : Xy) : Fin 3 → ℚ := ![p.1, p.2, 1 - p.1 - p.2]

/-- hdr::invert, transcribed: the cofactor formula over the determinant. -/
def inv3 (m : M3) : M3 :=
  let d := m 0 0 * (m 1 1 * m 2 2 - m 1 2 * m 2 1)
         - m 0 1 * (m 1 0 * m 2 2 - m 1 2 * m 2 0)
         + m 0 2 * (m 1 0 * m 2 1 - m 1 1 * m 2 0)
  !![(m 1 1 * m 2 2 - m 1 2 * m 2 1) / d, (m 0 2 * m 2 1 - m 0 1 * m 2 2) / d, (m 0 1 * m 1 2 - m 0 2 * m 1 1) / d;
     (m 1 2 * m 2 0 - m 1 0 * m 2 2) / d, (m 0 0 * m 2 2 - m 0 2 * m 2 0) / d, (m 0 2 * m 1 0 - m 0 0 * m 1 2) / d;
     (m 1 0 * m 2 1 - m 1 1 * m 2 0) / d, (m 0 1 * m 2 0 - m 0 0 * m 2 1) / d, (m 0 0 * m 1 1 - m 0 1 * m 1 0) / d]

/-- hdr::rgb_to_xyz, transcribed: the primaries' XYZ scaled so RGB (1,1,1) is white. -/
def rgbToXyz (P : Fin 3 → Xy) : M3 :=
  let m : M3 := Matrix.of fun i j => col (P j) i
  let s := inv3 m *ᵥ col d65
  Matrix.of fun i j => m i j * s j

/-- Linear PixlRGB → XYZ (pixlrgb::rgb_to_xyz) and back. -/
def M : M3 := rgbToXyz pixl
def Minv : M3 := inv3 M

/-- A chromaticity's coordinates in the triangle P (unnormalised: the RGB of the
    XYZ with X + Y + Z = 1). -/
def coords (P : Fin 3 → Xy) (p : Xy) : Fin 3 → ℚ := inv3 (rgbToXyz P) *ᵥ xyz1 p

/-! ## Invertibility -/

theorem det_M : M.det = M 0 0 * M 1 1 * M 2 2 - M 0 0 * M 1 2 * M 2 1 - M 0 1 * M 1 0 * M 2 2
    + M 0 1 * M 1 2 * M 2 0 + M 0 2 * M 1 0 * M 2 1 - M 0 2 * M 1 1 * M 2 0 :=
  Matrix.det_fin_three M

/-- det M lies in (0.75155, 0.75156): far from 0. -/
theorem det_bounds : (0.75155 : ℚ) < M.det ∧ M.det < 0.75156 := by
  rw [det_M]; decide +kernel

theorem det_ne_zero : M.det ≠ 0 := by
  have := det_bounds.1; intro h; rw [h] at this; norm_num at this

/-- The transcribed inverse is the inverse, exactly: the round trip RGB → XYZ → RGB
    is the identity in exact arithmetic. -/
theorem Minv_mul : Minv * M = 1 := by decide +kernel
theorem mul_Minv : M * Minv = 1 := by decide +kernel

/-- The inverse, as exact fractions (the README's ten-decimal table rounds these). -/
def MinvLit : M3 :=
  !![(4719563562/4831620875 : ℚ), (1166774812/4831620875 : ℚ), (-753762688/4831620875 : ℚ);
       (-104999363/214967125 : ℚ), (2630824483/1934704125 : ℚ), (185531983/1934704125 : ℚ);
       (1956563/1182579500 : ℚ), (-3800937/1182579500 : ℚ), (1087656563/1182579500 : ℚ)]

theorem Minv_eq : Minv = MinvLit := by decide +kernel

theorem roundtrip (v : Fin 3 → ℚ) : Minv *ᵥ (M *ᵥ v) = v := by
  rw [Matrix.mulVec_mulVec, Minv_mul, Matrix.one_mulVec]

/-! ## White point -/

/-- M · (1,1,1) = D65 at Y = 1, exactly. -/
theorem white : M *ᵥ ![1, 1, 1] = col d65 := by decide +kernel

/-- The luminance weights (the Y row) sum to exactly 1 … -/
theorem luma_sum : M 1 0 + M 1 1 + M 1 2 = 1 := by decide +kernel

/-- … and blue's is negative. -/
theorem luma_blue_neg : M 1 2 < 0 := by decide +kernel

/-- So a neutral (R = G = B = c) has luminance c, and white's chromaticity. -/
theorem neutral (c : ℚ) : M *ᵥ ![c, c, c] = c • col d65 := by
  have : (![c, c, c] : Fin 3 → ℚ) = c • ![1, 1, 1] := by ext i; fin_cases i <;> simp
  rw [this, Matrix.mulVec_smul, white]

/-! ## Linearity (edits commute with the move) -/

theorem move_smul (k : ℚ) (v : Fin 3 → ℚ) : M *ᵥ (k • v) = k • (M *ᵥ v) := Matrix.mulVec_smul M k v
theorem move_add (u v : Fin 3 → ℚ) : M *ᵥ (u + v) = M *ᵥ u + M *ᵥ v := Matrix.mulVec_add M u v

/-! ## Containment: every standard space is strictly inside -/

/-- Every primary of sRGB, Display P3, Adobe RGB and Rec.2020 has strictly positive
    barycentric coordinates in PixlRGB: each standard triangle lies strictly
    inside PixlRGB's (a triangle is the convex hull of its vertices). -/
theorem srgb_inside  : ∀ i j, 0 < coords pixl (srgb i) j := by decide +kernel
theorem p3_inside    : ∀ i j, 0 < coords pixl (p3 i) j := by decide +kernel
theorem adobe_inside : ∀ i j, 0 < coords pixl (adobe i) j := by decide +kernel
theorem rec2020_inside : ∀ i j, 0 < coords pixl (rec2020 i) j := by decide +kernel

/-- Strict: PixlRGB's red is outside Rec.2020 (its green coordinate there is negative). -/
theorem red_outside_rec2020 : coords rec2020 red 1 < 0 := by decide +kernel

/-- D65 is inside every one of them. -/
theorem white_inside : ∀ j, 0 < coords pixl d65 j := by decide +kernel

/-- Every vertex of the guard's visible range (VISIBLE_RANGE_XY) has PixlRGB
    coordinates (the RGB of its XYZ at X + Y + Z = 1) above 6·10⁻⁶ (the least is
    6.295·10⁻⁶, at the purple line's blue end): the whole range, its
    convex hull, is strictly inside PixlRGB's triangle. -/
theorem range_inside : ∀ p ∈ visibleRange, ∀ j, (6 / 1000000 : ℚ) < coords pixl p j := by
  have h : ∀ p ∈ visibleRange, ∀ j, (6 / 1000000 : ℚ) < (MinvLit *ᵥ xyz1 p) j := by decide +kernel
  intro p hp j
  have e : coords pixl p = MinvLit *ᵥ xyz1 p := by rw [← Minv_eq]; rfl
  rw [e]; exact h p hp j

end PixlRGB
