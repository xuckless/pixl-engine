import Mathlib

/-!
# The curves' joins

HLG (hdr::hlg_oetf, hdr::hlg_inverse_oetf) with c = ½ − a·ln(4a) as BT.2100
defines it; sRGB (IEC 61966-2-1) as Little CMS evaluates it; the white-balance
locus (grade_run::planckian_xy, daylight_xy).
-/

namespace PixlRGB.Joins

open Real

/-! ## HLG, for any 0 < a < 1/4 (BT.2100's a = 0.17883277) -/

variable {a : ℝ}

noncomputable def hb (a : ℝ) : ℝ := 1 - 4 * a
noncomputable def hc (a : ℝ) : ℝ := 1 / 2 - a * log (4 * a)

noncomputable def oetf (a L : ℝ) : ℝ := if L ≤ 1 / 12 then sqrt (3 * L) else a * log (12 * L - hb a) + hc a
noncomputable def ioetf (a E : ℝ) : ℝ := if E ≤ 1 / 2 then E ^ 2 / 3 else (exp ((E - hc a) / a) + hb a) / 12

/-- The log piece reaches ½ at 1/12, where the root piece ends. -/
theorem oetf_join (_ha : 0 < a) : a * log (12 * (1 / 12) - hb a) + hc a = 1 / 2 ∧ sqrt (3 * (1 / 12)) = 1 / 2 := by
  constructor
  · simp only [hb, hc]; ring_nf
  · rw [show (3 : ℝ) * (1 / 12) = (1 / 2) ^ 2 by norm_num, sqrt_sq (by norm_num)]

/-- Both pieces have slope 3 at 1/12: the join is C¹. -/
theorem oetf_slopes (ha : 0 < a) :
    HasDerivAt (fun L => sqrt (3 * L)) 3 (1 / 12) ∧
      HasDerivAt (fun L => a * log (12 * L - hb a) + hc a) 3 (1 / 12) := by
  constructor
  · have h := ((hasDerivAt_id' (x := (1 / 12 : ℝ))).const_mul 3).sqrt (by norm_num)
    refine h.congr_deriv ?_
    rw [show (3 : ℝ) * (1 / 12) = (1 / 2) ^ 2 by norm_num, sqrt_sq (by norm_num)]; norm_num
  · have h4 : (12 : ℝ) * (1 / 12) - hb a = 4 * a := by simp only [hb]; ring
    have hl := (((hasDerivAt_id' (x := (1 / 12 : ℝ))).const_mul 12).sub_const (hb a)).log
      (by rw [h4]; positivity)
    refine ((hl.const_mul a).add_const (hc a)).congr_deriv ?_
    rw [h4]; field_simp; try norm_num

theorem ioetf_join (ha : 0 < a) : (exp ((1 / 2 - hc a) / a) + hb a) / 12 = 1 / 12 ∧ (1 / 2 : ℝ) ^ 2 / 3 = 1 / 12 := by
  refine ⟨?_, by norm_num⟩
  have : (1 / 2 - hc a) / a = log (4 * a) := by simp only [hc]; field_simp; try ring
  rw [this, exp_log (by positivity)]; simp [hb]; try ring

/-- **The OETF strictly increases** across the join. -/
theorem oetf_strictMonoOn (ha : 0 < a) : StrictMonoOn (oetf a) (Set.Ici 0) := by
  intro x hx y hy hxy
  simp only [Set.mem_Ici] at hx hy
  have hlog : ∀ L, 1 / 12 < L → 1 / 2 < a * log (12 * L - hb a) + hc a := by
    intro L hL
    have h4 : 4 * a < 12 * L - hb a := by simp [hb]; linarith
    have := log_lt_log (by positivity) h4
    simp only [hc]; nlinarith
  unfold oetf
  split_ifs with h1 h2 h2
  · exact sqrt_lt_sqrt (by linarith) (by linarith)
  · calc sqrt (3 * x) ≤ sqrt (3 * (1 / 12)) := sqrt_le_sqrt (by linarith)
      _ = 1 / 2 := (oetf_join ha).2
      _ < _ := hlog y (not_le.mp h2)
  · exact absurd (le_trans hxy.le h2) h1
  · have hx4 : 0 < 12 * x - hb a := by simp [hb]; push_neg at h1; nlinarith
    exact by
      have := log_lt_log hx4 (by linarith : 12 * x - hb a < 12 * y - hb a)
      nlinarith

/-- **The pair round-trips**: ioetf (oetf L) = L for every L ≥ 0. -/
theorem ioetf_oetf (ha : 0 < a) {L : ℝ} (hL : 0 ≤ L) : ioetf a (oetf a L) = L := by
  unfold oetf
  split_ifs with h
  · have hs : sqrt (3 * L) ≤ 1 / 2 := by
      calc sqrt (3 * L) ≤ sqrt (3 * (1 / 12)) := sqrt_le_sqrt (by linarith)
        _ = 1 / 2 := (oetf_join ha).2
    unfold ioetf; rw [if_pos hs, sq_sqrt (by linarith)]; ring
  · push_neg at h
    have h4 : 4 * a < 12 * L - hb a := by simp [hb]; linarith
    have hpos : 0 < 12 * L - hb a := by linarith [show 0 < 4 * a by positivity]
    have hgt : ¬ (a * log (12 * L - hb a) + hc a ≤ 1 / 2) := by
      have := log_lt_log (by positivity) h4
      simp only [hc]; push_neg; nlinarith
    unfold ioetf; rw [if_neg hgt]
    have : (a * log (12 * L - hb a) + hc a - hc a) / a = log (12 * L - hb a) := by field_simp; ring
    rw [this, exp_log hpos]; ring

/-! ## sRGB at its published joins

encode: 12.92·x below 0.0031308, 1.055·x^(5/12) − 0.055 above.
decode (Little CMS type 4, cms::SRGB_PARAMS): e/12.92 below 0.04045,
((e + 0.055)/1.055)^(12/5) above. -/

theorem rpow_gt_of {x lo : ℝ} {p q : ℕ} (hx : 0 < x) (hlo : 0 < lo) (hq : 0 < q)
    (h : lo ^ q < x ^ p) : lo < x ^ ((p : ℝ) / q) := by
  by_contra hc; push_neg at hc
  have h1 : (x ^ ((p : ℝ) / q)) ^ q ≤ lo ^ q := pow_le_pow_left₀ (rpow_nonneg hx.le _) hc q
  rw [← rpow_natCast, ← rpow_mul hx.le, div_mul_cancel₀ _ (by exact_mod_cast hq.ne'), rpow_natCast] at h1
  linarith

theorem rpow_lt_of {x hi : ℝ} {p q : ℕ} (hx : 0 < x) (hq : 0 < q)
    (h : x ^ p < hi ^ q) (hhi : 0 < hi) : x ^ ((p : ℝ) / q) < hi := by
  by_contra hc; push_neg at hc
  have h1 : hi ^ q ≤ (x ^ ((p : ℝ) / q)) ^ q := pow_le_pow_left₀ hhi.le hc q
  rw [← rpow_natCast (x ^ _), ← rpow_mul hx.le, div_mul_cancel₀ _ (by exact_mod_cast hq.ne'), rpow_natCast] at h1
  linarith

noncomputable def encPow (x : ℝ) : ℝ := 1.055 * x ^ ((5 : ℕ) / (12 : ℕ) : ℝ) - 0.055
noncomputable def decPow (e : ℝ) : ℝ := ((e + 0.055) / 1.055) ^ ((12 : ℕ) / (5 : ℕ) : ℝ)

/-- **The encode steps down** at 0.0031308: its power piece starts 2.85e-8 below
    where the linear piece ends. -/
theorem encode_steps_down :
    -2.86e-8 < encPow 0.0031308 - 12.92 * 0.0031308 ∧ encPow 0.0031308 - 12.92 * 0.0031308 < -2.84e-8 := by
  have lo := rpow_gt_of (x := 0.0031308) (lo := 0.0904738459551) (p := 5) (q := 12) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
  have hi := rpow_lt_of (x := 0.0031308) (hi := 0.0904738459552) (p := 5) (q := 12) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
  unfold encPow; push_cast at lo hi ⊢; constructor <;> linarith

/-- The step never reaches an 8- or 16-bit code: both sides round to the same
    one (2651/65535 and 10/255: the step lies strictly inside each cell). -/
theorem encode_step_in_one_code :
    (5301 / 131070 : ℚ) < 1292 / 100 * (31308 / 10000000) - 286 / 10000000000 ∧
    (1292 / 100 * (31308 / 10000000) : ℚ) < 5303 / 131070 ∧
    (19 / 510 : ℚ) < 1292 / 100 * (31308 / 10000000) - 286 / 10000000000 ∧
    (1292 / 100 * (31308 / 10000000) : ℚ) < 21 / 510 := by
  refine ⟨?_, ?_, ?_, ?_⟩ <;> norm_num

/-- The decode steps up, so it is monotone: 2.33e-9 at 0.04045. -/
theorem decode_steps_up :
    2.32e-9 < decPow 0.04045 - 0.04045 / 12.92 ∧ decPow 0.04045 - 0.04045 / 12.92 < 2.34e-9 := by
  have lo := rpow_gt_of (x := (0.04045 + 0.055) / 1.055) (lo := 0.0031308072830) (p := 12) (q := 5) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
  have hi := rpow_lt_of (x := (0.04045 + 0.055) / 1.055) (hi := 0.0031308072831) (p := 12) (q := 5) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
  unfold decPow; push_cast at lo hi ⊢; constructor <;> linarith

/-- The two encode pieces cross twice: the power piece is above the linear one at
    0.00304 and below it at 0.0031308, so a split between the crossings would
    step up. Little CMS's reversed type 4 splits past them, as the IEC number does;
    PIXL keeps its arithmetic (pitfalls item 21) and proves the step harmless above. -/
theorem encode_pieces_cross : 12.92 * 0.00304 < encPow 0.00304 := by
  have lo := rpow_gt_of (x := 0.00304) (lo := 0.0893711459187) (p := 5) (q := 12) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
  unfold encPow; push_cast at lo ⊢; linarith

/-! ## The white-balance locus (Kim et al.'s Planckian y, CIE daylight x) -/

def kimX (t : ℚ) : ℚ := -0.2661239e9 / t ^ 3 - 0.2343589e6 / t ^ 2 + 0.8776956e3 / t + 0.179910
def kimYBelow (x : ℚ) : ℚ := -1.1063814 * x ^ 3 - 1.34811020 * x ^ 2 + 2.18555832 * x - 0.20219683
def kimYAbove (x : ℚ) : ℚ := -0.9549476 * x ^ 3 - 1.37418593 * x ^ 2 + 2.09137015 * x - 0.16748867
def dayBelow (t : ℚ) : ℚ := 0.244063 + 0.09911e3 / t + 2.9678e6 / t ^ 2 - 4.6070e9 / t ^ 3
def dayAbove (t : ℚ) : ℚ := 0.237040 + 0.24748e3 / t + 1.9018e6 / t ^ 2 - 2.0064e9 / t ^ 3

/-- The published pieces step: y by 5.1e-6 at 2222 K, x by −4.6e-7 at 7000 K. -/
theorem kim_y_steps : 5.09e-6 < kimYAbove (kimX 2222) - kimYBelow (kimX 2222) ∧
    kimYAbove (kimX 2222) - kimYBelow (kimX 2222) < 5.10e-6 := by
  constructor <;> norm_num [kimX, kimYAbove, kimYBelow]

theorem daylight_x_steps : -4.64e-7 < dayAbove 7000 - dayBelow 7000 ∧ dayAbove 7000 - dayBelow 7000 < -4.63e-7 := by
  constructor <;> norm_num [dayAbove, dayBelow]

/-- The code's pieces, each shifted by its join's step, meet there exactly. -/
theorem shifted_meets (f g : ℚ → ℚ) (j : ℚ) : f j + (g j - f j) = g j := by ring

end PixlRGB.Joins
