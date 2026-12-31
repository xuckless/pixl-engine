import Mathlib
import PixlRGB.Grade

/-!
# HSV (grade_run::rgb_to_hsv, hsv_to_rgb; common.wgsl the same), in exact arithmetic

rem_euclid(a, b) for b > 0 is a − b·⌊a/b⌋; \`h as u32\` of a value in [0, 6) is its
floor. The ties at a sector's start (two channels equal to the largest) are
broken as the code breaks them: red first, then green.
-/

namespace PixlRGB.Hsv

noncomputable def remE (a b : ℝ) : ℝ := a - b * ⌊a / b⌋

theorem remE_eq {a b : ℝ} (n : ℤ) (hb : 0 < b) (h0 : n * b ≤ a) (h1 : a < (n + 1) * b) :
    remE a b = a - n * b := by
  unfold remE
  have : ⌊a / b⌋ = n := by
    rw [Int.floor_eq_iff]; constructor
    · rw [le_div_iff₀ hb]; exact h0
    · rw [div_lt_iff₀ hb]; exact h1
  rw [this]; ring

noncomputable def sector (k : ℕ) (c x m : ℝ) : ℝ × ℝ × ℝ :=
  match k with
  | 0 => (c + m, x + m, m)
  | 1 => (x + m, c + m, m)
  | 2 => (m, c + m, x + m)
  | 3 => (m, x + m, c + m)
  | 4 => (x + m, m, c + m)
  | _ => (c + m, m, x + m)

noncomputable def hsvToRgb (h s v : ℝ) : ℝ × ℝ × ℝ :=
  sector ⌊remE h 360 / 60⌋₊ (v * s) (v * s * (1 - |remE (remE h 360 / 60) 2 - 1|)) (v - v * s)

noncomputable def hueOf (r g b : ℝ) : ℝ :=
  let mx := max (max r g) b
  let c := mx - min (min r g) b
  if c ≤ 0 then 0
  else if mx = r then 60 * remE ((g - b) / c) 6
  else if mx = g then 60 * ((b - r) / c + 2)
  else 60 * ((r - g) / c + 4)

noncomputable def rgbToHsv (p : ℝ × ℝ × ℝ) : ℝ × ℝ × ℝ :=
  let mx := max (max p.1 p.2.1) p.2.2
  let c := mx - min (min p.1 p.2.1) p.2.2
  (remE (hueOf p.1 p.2.1 p.2.2) 360, if 0 < mx then c / mx else 0, mx)

macro "mx3" : tactic => `(tactic| (refine le_antisymm (max_le (max_le ?_ ?_) ?_) ?_ <;> first | linarith | (simp only [le_max_iff]; first | (left; left; linarith) | (left; right; linarith) | (right; linarith))))
macro "mn3" : tactic => `(tactic| (refine le_antisymm ?_ (le_min (le_min ?_ ?_) ?_) <;> first | linarith | (simp only [min_le_iff]; first | (left; left; linarith) | (left; right; linarith) | (right; linarith))))

/-- rgb_to_hsv of a pixel whose largest channel is v and least v − v·s, s > 0. -/
theorem finish {r g b h s v : ℝ} (h0 : 0 ≤ h) (h1 : h < 360) (hv : 0 < v)
    (hmx : max (max r g) b = v) (hmn : min (min r g) b = v - v * s)
    (hue : (if v = r then 60 * remE ((g - b) / (v - (v - v * s))) 6
      else if v = g then 60 * ((b - r) / (v - (v - v * s)) + 2)
      else 60 * ((r - g) / (v - (v - v * s)) + 4)) = h) (hs : 0 < s := by assumption) :
    rgbToHsv (r, g, b) = (h, s, v) := by
  have hc : 0 < v * s := mul_pos hv hs
  have hue' : hueOf r g b = h := by
    unfold hueOf; simp only [hmx, hmn]
    rw [if_neg (by linarith)]
    simp only [eq_comm (a := v)] at hue ⊢
    exact hue
  unfold rgbToHsv
  simp only
  rw [hmx, hmn, hue', if_pos hv, remE_eq 0 (by norm_num) (by simpa using h0) (by simpa using h1)]
  refine Prod.ext (by simp) (Prod.ext ?_ rfl)
  simp only; field_simp; ring

/-- **The round trip is exact**: rgb_to_hsv (hsv_to_rgb h s v) = (h, s, v) for
    h ∈ [0, 360), s ∈ (0, 1], v > 0, at every sector's start too (the ties the
    code breaks red first, then green). So two hue rotations compose, and a
    rotation by 0 is the identity, in exact arithmetic. -/
theorem roundtrip {h s v : ℝ} (h0 : 0 ≤ h) (h1 : h < 360) (hs0 : 0 < s) (hs1 : s ≤ 1) (hv : 0 < v) :
    rgbToHsv (hsvToRgb h s v) = (h, s, v) := by
  have hr : remE h 360 = h := by
    rw [remE_eq 0 (by norm_num) (by simpa using h0) (by simpa using h1)]; ring
  have hc : 0 < v * s := mul_pos hv hs0
  have hm : 0 ≤ v - v * s := by nlinarith
  obtain ⟨k, hk⟩ : ∃ k, ⌊h / 60⌋₊ = k := ⟨_, rfl⟩
  obtain ⟨f, hf⟩ : ∃ f, f = h / 60 - k := ⟨_, rfl⟩
  have hk0 : (k : ℝ) ≤ h / 60 := hk ▸ Nat.floor_le (by positivity)
  have hk1 : h / 60 < k + 1 := hk ▸ Nat.lt_floor_add_one _
  have hk6 : k < 6 := by
    have : (k : ℝ) < 6 := by linarith
    exact_mod_cast this
  have hf0 : 0 ≤ f := by linarith
  have hf1 : f < 1 := by linarith
  have hh : h = 60 * (k + f) := by rw [hf]; ring
  have xc : v * s * f ≤ v * s := by nlinarith
  have x0 : 0 ≤ v * s * f := by positivity
  have hab : |f - 1| = 1 - f := by rw [abs_of_neg (by linarith)]; ring
  have hab1 : |1 + f - 1| = f := by rw [show 1 + f - 1 = f by ring, abs_of_nonneg hf0]
  have hvsf : ∀ t : ℝ, t < 1 → v * s * t ≠ v * s := fun t ht e => by nlinarith
  have hq : ∀ q : ℝ, q + (v - v * s) - (v - v * s) = q := fun q => by ring
  have hq2 : ∀ q : ℝ, v - v * s - (q + (v - v * s)) = -q := fun q => by ring
  have hq3 : ∀ a b : ℝ, a + (v - v * s) - (b + (v - v * s)) = a - b := fun a b => by ring
  have hd : ∀ q : ℝ, v * s * q / (v * s) = q := fun q => by field_simp
  have hd1 : v * s / (v * s) = 1 := div_self hc.ne'
  have hdn : ∀ q : ℝ, -(v * s * q) / (v * s) = -q := fun q => by field_simp
  have hdn1 : -(v * s) / (v * s) = -1 := by field_simp
  have hds : ∀ q : ℝ, (v * s - v * s * q) / (v * s) = 1 - q := fun q => by field_simp
  have hds2 : ∀ q : ℝ, (v * s * q - v * s) / (v * s) = q - 1 := fun q => by field_simp
  unfold hsvToRgb
  rw [hr, hk]
  interval_cases k
  all_goals simp only [Nat.cast_ofNat, Nat.cast_zero, Nat.cast_one] at hh

  · -- sector 0
    have hx : h / 60 = 0 + f := by rw [hh]; ring
    have hrem : remE ((0 : ℝ) + f) 2 = f := by
      rw [remE_eq 0 (by norm_num) (by push_cast; linarith) (by push_cast; linarith)]; push_cast; ring
    rw [hx, hrem]
    simp only [sector]
    rw [hab]
    refine finish h0 h1 hv (by mx3) (by mn3) ?_
    rw [show v - (v - v * s) = v * s by ring]
    simp only [hq, hq2, hq3, sub_self, zero_div, sub_sub_cancel, hd, hd1, hdn, hdn1, hds, hds2]
    rw [if_pos (by ring)]; (first | (rw [remE_eq 0 (by norm_num) (by push_cast; linarith) (by push_cast; linarith), hh]; push_cast; ring) | (rw [remE_eq (-1) (by norm_num) (by push_cast; linarith) (by push_cast; linarith), hh]; push_cast; ring) | (rw [hh]; ring))
  · -- sector 1
    have hx : h / 60 = 1 + f := by rw [hh]; ring
    have hrem : remE ((1 : ℝ) + f) 2 = 1 + f := by
      rw [remE_eq 0 (by norm_num) (by push_cast; linarith) (by push_cast; linarith)]; push_cast; ring
    rw [hx, hrem]
    simp only [sector]
    rw [hab1]
    refine finish h0 h1 hv (by mx3) (by mn3) ?_
    rw [show v - (v - v * s) = v * s by ring]
    simp only [hq, hq2, hq3, sub_self, zero_div, sub_sub_cancel, hd, hd1, hdn, hdn1, hds, hds2]
    rcases hf0.eq_or_lt with e | p
    · subst e; rw [if_pos (by ring)]; (first | (rw [remE_eq 0 (by norm_num) (by push_cast; linarith) (by push_cast; linarith), hh]; push_cast; ring) | (rw [remE_eq (-1) (by norm_num) (by push_cast; linarith) (by push_cast; linarith), hh]; push_cast; ring) | (rw [hh]; ring))
    · rw [if_neg (fun e => hvsf (1 - f) (by linarith) (by linarith)), if_pos (by ring)]; (first | (rw [remE_eq 0 (by norm_num) (by push_cast; linarith) (by push_cast; linarith), hh]; push_cast; ring) | (rw [remE_eq (-1) (by norm_num) (by push_cast; linarith) (by push_cast; linarith), hh]; push_cast; ring) | (rw [hh]; ring))
  · -- sector 2
    have hx : h / 60 = 2 + f := by rw [hh]; ring
    have hrem : remE ((2 : ℝ) + f) 2 = f := by
      rw [remE_eq 1 (by norm_num) (by push_cast; linarith) (by push_cast; linarith)]; push_cast; ring
    rw [hx, hrem]
    simp only [sector]
    rw [hab]
    refine finish h0 h1 hv (by mx3) (by mn3) ?_
    rw [show v - (v - v * s) = v * s by ring]
    simp only [hq, hq2, hq3, sub_self, zero_div, sub_sub_cancel, hd, hd1, hdn, hdn1, hds, hds2]
    rw [if_neg (by intro e; linarith), if_pos (by ring)]; (first | (rw [remE_eq 0 (by norm_num) (by push_cast; linarith) (by push_cast; linarith), hh]; push_cast; ring) | (rw [remE_eq (-1) (by norm_num) (by push_cast; linarith) (by push_cast; linarith), hh]; push_cast; ring) | (rw [hh]; ring))
  · -- sector 3
    have hx : h / 60 = 3 + f := by rw [hh]; ring
    have hrem : remE ((3 : ℝ) + f) 2 = 1 + f := by
      rw [remE_eq 1 (by norm_num) (by push_cast; linarith) (by push_cast; linarith)]; push_cast; ring
    rw [hx, hrem]
    simp only [sector]
    rw [hab1]
    refine finish h0 h1 hv (by mx3) (by mn3) ?_
    rw [show v - (v - v * s) = v * s by ring]
    simp only [hq, hq2, hq3, sub_self, zero_div, sub_sub_cancel, hd, hd1, hdn, hdn1, hds, hds2]
    rw [if_neg (by intro e; linarith)]
    rcases hf0.eq_or_lt with e | p
    · subst e; rw [if_pos (by ring)]; (first | (rw [remE_eq 0 (by norm_num) (by push_cast; linarith) (by push_cast; linarith), hh]; push_cast; ring) | (rw [remE_eq (-1) (by norm_num) (by push_cast; linarith) (by push_cast; linarith), hh]; push_cast; ring) | (rw [hh]; ring))
    · rw [if_neg (fun e => hvsf (1 - f) (by linarith) (by linarith))]; (first | (rw [remE_eq 0 (by norm_num) (by push_cast; linarith) (by push_cast; linarith), hh]; push_cast; ring) | (rw [remE_eq (-1) (by norm_num) (by push_cast; linarith) (by push_cast; linarith), hh]; push_cast; ring) | (rw [hh]; ring))
  · -- sector 4
    have hx : h / 60 = 4 + f := by rw [hh]; ring
    have hrem : remE ((4 : ℝ) + f) 2 = f := by
      rw [remE_eq 2 (by norm_num) (by push_cast; linarith) (by push_cast; linarith)]; push_cast; ring
    rw [hx, hrem]
    simp only [sector]
    rw [hab]
    refine finish h0 h1 hv (by mx3) (by mn3) ?_
    rw [show v - (v - v * s) = v * s by ring]
    simp only [hq, hq2, hq3, sub_self, zero_div, sub_sub_cancel, hd, hd1, hdn, hdn1, hds, hds2]
    rw [if_neg (fun e => hvsf f hf1 (by linarith)), if_neg (by intro e; linarith)]; (first | (rw [remE_eq 0 (by norm_num) (by push_cast; linarith) (by push_cast; linarith), hh]; push_cast; ring) | (rw [remE_eq (-1) (by norm_num) (by push_cast; linarith) (by push_cast; linarith), hh]; push_cast; ring) | (rw [hh]; ring))
  · -- sector 5
    have hx : h / 60 = 5 + f := by rw [hh]; ring
    have hrem : remE ((5 : ℝ) + f) 2 = 1 + f := by
      rw [remE_eq 2 (by norm_num) (by push_cast; linarith) (by push_cast; linarith)]; push_cast; ring
    rw [hx, hrem]
    simp only [sector]
    rw [hab1]
    refine finish h0 h1 hv (by mx3) (by mn3) ?_
    rw [show v - (v - v * s) = v * s by ring]
    simp only [hq, hq2, hq3, sub_self, zero_div, sub_sub_cancel, hd, hd1, hdn, hdn1, hds, hds2]
    rw [if_pos (by ring)]; (first | (rw [remE_eq 0 (by norm_num) (by push_cast; linarith) (by push_cast; linarith), hh]; push_cast; ring) | (rw [remE_eq (-1) (by norm_num) (by push_cast; linarith) (by push_cast; linarith), hh]; push_cast; ring) | (rw [hh]; ring))

/-! ## The HSL bands as one function on the hue circle

band_adjust_at picks the segment i = partition_point(c ≤ h) − 1 and blends seg a i;
band 8 is band 0 (a 8 = a 0). Written as one closed form F (a ramp sum), every
segment's blend equals F on its closed segment, so the code's choice of segment
never matters at a centre, and F lifted to ℝ/360 is continuous: no jump anywhere,
360° = 0° included. -/

open PixlRGB.Grade in
noncomputable def sl (a : Fin 9 → ℝ) (i : Fin 8) : ℝ :=
  (a i.succ - a i.castSucc) / (centres i.succ - centres i.castSucc)

open PixlRGB.Grade in
noncomputable def bandF (a : Fin 9 → ℝ) (h : ℝ) : ℝ :=
  a 0 + sl a 0 * h + (sl a 1 - sl a 0) * max 0 (h - 30) + (sl a 2 - sl a 1) * max 0 (h - 60)
    + (sl a 3 - sl a 2) * max 0 (h - 120) + (sl a 4 - sl a 3) * max 0 (h - 180)
    + (sl a 5 - sl a 4) * max 0 (h - 240) + (sl a 6 - sl a 5) * max 0 (h - 275)
    + (sl a 7 - sl a 6) * max 0 (h - 315)

theorem ramp_on {c h : ℝ} (hc : c ≤ h) : max 0 (h - c) = h - c := max_eq_right (by linarith)
theorem ramp_off {c h : ℝ} (hc : h ≤ c) : max 0 (h - c) = 0 := max_eq_left (by linarith)

open PixlRGB.Grade in
/-- Every segment's blend is F on its closed segment. -/
theorem seg_eq_bandF (a : Fin 9 → ℝ) (i : Fin 8) {h : ℝ}
    (h0 : centres i.castSucc ≤ h) (h1 : h ≤ centres i.succ) : seg a i h = bandF a h := by
  fin_cases i
  · simp only [centres, seg, bandF, sl] at h0 h1 ⊢
    norm_num at h0 h1 ⊢
    rw [ramp_off (c := 30) (h := h) (by linarith), ramp_off (c := 60) (h := h) (by linarith), ramp_off (c := 120) (h := h) (by linarith), ramp_off (c := 180) (h := h) (by linarith), ramp_off (c := 240) (h := h) (by linarith), ramp_off (c := 275) (h := h) (by linarith), ramp_off (c := 315) (h := h) (by linarith)]
    ring
  · simp only [centres, seg, bandF, sl] at h0 h1 ⊢
    norm_num at h0 h1 ⊢
    rw [ramp_on (c := 30) (h := h) (by linarith), ramp_off (c := 60) (h := h) (by linarith), ramp_off (c := 120) (h := h) (by linarith), ramp_off (c := 180) (h := h) (by linarith), ramp_off (c := 240) (h := h) (by linarith), ramp_off (c := 275) (h := h) (by linarith), ramp_off (c := 315) (h := h) (by linarith)]
    ring
  · simp only [centres, seg, bandF, sl] at h0 h1 ⊢
    norm_num at h0 h1 ⊢
    rw [ramp_on (c := 30) (h := h) (by linarith), ramp_on (c := 60) (h := h) (by linarith), ramp_off (c := 120) (h := h) (by linarith), ramp_off (c := 180) (h := h) (by linarith), ramp_off (c := 240) (h := h) (by linarith), ramp_off (c := 275) (h := h) (by linarith), ramp_off (c := 315) (h := h) (by linarith)]
    ring
  · simp only [centres, seg, bandF, sl] at h0 h1 ⊢
    norm_num at h0 h1 ⊢
    rw [ramp_on (c := 30) (h := h) (by linarith), ramp_on (c := 60) (h := h) (by linarith), ramp_on (c := 120) (h := h) (by linarith), ramp_off (c := 180) (h := h) (by linarith), ramp_off (c := 240) (h := h) (by linarith), ramp_off (c := 275) (h := h) (by linarith), ramp_off (c := 315) (h := h) (by linarith)]
    ring
  · simp only [centres, seg, bandF, sl] at h0 h1 ⊢
    norm_num at h0 h1 ⊢
    rw [ramp_on (c := 30) (h := h) (by linarith), ramp_on (c := 60) (h := h) (by linarith), ramp_on (c := 120) (h := h) (by linarith), ramp_on (c := 180) (h := h) (by linarith), ramp_off (c := 240) (h := h) (by linarith), ramp_off (c := 275) (h := h) (by linarith), ramp_off (c := 315) (h := h) (by linarith)]
    ring
  · simp only [centres, seg, bandF, sl] at h0 h1 ⊢
    norm_num at h0 h1 ⊢
    rw [ramp_on (c := 30) (h := h) (by linarith), ramp_on (c := 60) (h := h) (by linarith), ramp_on (c := 120) (h := h) (by linarith), ramp_on (c := 180) (h := h) (by linarith), ramp_on (c := 240) (h := h) (by linarith), ramp_off (c := 275) (h := h) (by linarith), ramp_off (c := 315) (h := h) (by linarith)]
    ring
  · simp only [centres, seg, bandF, sl] at h0 h1 ⊢
    norm_num at h0 h1 ⊢
    rw [ramp_on (c := 30) (h := h) (by linarith), ramp_on (c := 60) (h := h) (by linarith), ramp_on (c := 120) (h := h) (by linarith), ramp_on (c := 180) (h := h) (by linarith), ramp_on (c := 240) (h := h) (by linarith), ramp_on (c := 275) (h := h) (by linarith), ramp_off (c := 315) (h := h) (by linarith)]
    ring
  · simp only [centres, seg, bandF, sl] at h0 h1 ⊢
    norm_num at h0 h1 ⊢
    rw [ramp_on (c := 30) (h := h) (by linarith), ramp_on (c := 60) (h := h) (by linarith), ramp_on (c := 120) (h := h) (by linarith), ramp_on (c := 180) (h := h) (by linarith), ramp_on (c := 240) (h := h) (by linarith), ramp_on (c := 275) (h := h) (by linarith), ramp_on (c := 315) (h := h) (by linarith)]
    ring

open PixlRGB.Grade in
theorem bandF_wraps (a : Fin 9 → ℝ) (hw : a 8 = a 0) : bandF a 0 = bandF a (0 + 360) := by
  have e := seg_eq_bandF a 7 (h := 360) (by simp [centres]; norm_num) (by simp [centres])
  have s := (seg_ends a 7).2
  simp only [centres] at s
  rw [zero_add, ← e]
  norm_num at s
  rw [s, hw]
  simp [bandF]

theorem bandF_continuous (a : Fin 9 → ℝ) : Continuous (bandF a) := by
  unfold bandF; fun_prop

instance : Fact ((0 : ℝ) < 360) := ⟨by norm_num⟩

/-- **The bands are continuous on the hue circle**: F lifted to ℝ/360ℤ. -/
theorem bands_continuous_on_circle (a : Fin 9 → ℝ) (hw : a 8 = a 0) :
    Continuous (AddCircle.liftIco (360 : ℝ) 0 (bandF a)) :=
  AddCircle.liftIco_continuous (bandF_wraps a hw) (bandF_continuous a).continuousOn

end PixlRGB.Hsv
