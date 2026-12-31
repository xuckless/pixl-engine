import Mathlib

/-!
# The grade's per-pixel operations (src/color/grade_run.rs), in exact arithmetic

Each theorem names the code it covers. A rounding caveat, where there is one,
is in proofs/pixlrgb/README.md.
-/

namespace PixlRGB.Grade

open Finset

/-! ## scale_chroma: v ↦ l + (v − l)·f about the pixel's luma l = Σ wᵢvᵢ
(Primary's saturation, Vibrance, the saturation curves, CDL's saturation) -/

def lum (w v : Fin 3 → ℝ) : ℝ := w 0 * v 0 + w 1 * v 1 + w 2 * v 2

def chroma (w : Fin 3 → ℝ) (f : ℝ) (v : Fin 3 → ℝ) : Fin 3 → ℝ :=
  fun i => lum w v + (v i - lum w v) * f

variable {w : Fin 3 → ℝ}

/-- Luminance is kept whenever the weights sum to 1 (PixlRGB's do: Space.luma_sum;
    CDL's Rec.709 weights do too, so CDL keeps *Rec.709* luma, by the ASC's spec). -/
theorem chroma_lum (hw : w 0 + w 1 + w 2 = 1) (f : ℝ) (v : Fin 3 → ℝ) :
    lum w (chroma w f v) = lum w v := by
  simp only [lum, chroma]
  linear_combination ((w 0 * v 0 + w 1 * v 1 + w 2 * v 2) * (1 - f)) * hw

theorem chroma_one (v : Fin 3 → ℝ) : chroma w 1 v = v := by
  funext i; simp [chroma]

/-- A neutral is a fixed point at every factor. -/
theorem chroma_neutral (hw : w 0 + w 1 + w 2 = 1) (f c : ℝ) :
    chroma w f (fun _ => c) = fun _ => c := by
  funext i; simp only [chroma, lum]
  have : w 0 * c + w 1 * c + w 2 * c = c := by linear_combination c * hw
  rw [this]; ring

/-- Two saturation steps are one, at the product. -/
theorem chroma_comp (hw : w 0 + w 1 + w 2 = 1) (f g : ℝ) (v : Fin 3 → ℝ) :
    chroma w g (chroma w f v) = chroma w (f * g) v := by
  funext i
  have h := chroma_lum hw f v
  simp only [chroma] at h ⊢
  rw [h]; ring

/-- Factor 0 is the pixel's grey. -/
theorem chroma_zero (v : Fin 3 → ℝ) : chroma w 0 v = fun _ => lum w v := by
  funext i; simp [chroma]

/-- Every channel difference scales by f: a factor ≥ 0 keeps the hue's direction,
    a negative one turns it by 180° (as the code's comments state). -/
theorem chroma_diff (f : ℝ) (v : Fin 3 → ℝ) (i j : Fin 3) :
    chroma w f v i - chroma w f v j = f * (v i - v j) := by
  simp only [chroma]; ring

/-! ## Primary's per-channel steps (apply_primary, LumaPrimary::transfer) -/

def liftGain (lift gain v : ℝ) : ℝ := lift + v * (gain - lift)

theorem liftGain_ends (lift gain : ℝ) : liftGain lift gain 0 = lift ∧ liftGain lift gain 1 = gain := by
  constructor <;> simp [liftGain]

theorem liftGain_identity (v : ℝ) : liftGain 0 1 v = v := by simp [liftGain]

theorem liftGain_strictMono {lift gain : ℝ} (h : lift < gain) : StrictMono (liftGain lift gain) :=
  fun a b hab => by simp only [liftGain]; nlinarith

def contrast (pivot k v : ℝ) : ℝ := pivot + (v - pivot) * k

theorem contrast_pivot (pivot k : ℝ) : contrast pivot k pivot = pivot := by simp [contrast]

theorem contrast_comp (pivot k₁ k₂ v : ℝ) :
    contrast pivot k₂ (contrast pivot k₁ v) = contrast pivot (k₁ * k₂) v := by
  simp only [contrast]; ring

theorem exposure_comp (v a b : ℝ) : v * (2 : ℝ) ^ a * (2 : ℝ) ^ b = v * (2 : ℝ) ^ (a + b) := by
  rw [Real.rpow_add (by norm_num)]; ring

/-- The gamma step: v^(1/γ) at and above 0, the identity below (Pass 126b). -/
noncomputable def gammaStep (g v : ℝ) : ℝ := if 0 ≤ v then v ^ (1 / g) else v

/-- **One curve over all of ℝ**: the identity below 0 and the power above meet at 0,
    and together they strictly increase, so a negative sample never overtakes a
    positive one. -/
theorem gammaStep_strictMono {g : ℝ} (hg : 0 < g) : StrictMono (gammaStep g) := by
  intro a b hab
  have hp : 0 < 1 / g := by positivity
  unfold gammaStep
  by_cases ha : 0 ≤ a
  · have hb : 0 ≤ b := le_trans ha hab.le
    rw [if_pos ha, if_pos hb]; exact Real.rpow_lt_rpow ha hab hp
  · rw [if_neg ha]
    by_cases hb : 0 ≤ b
    · rw [if_pos hb]; have := Real.rpow_nonneg hb (1 / g); linarith [not_le.mp ha]
    · rw [if_neg hb]; exact hab

theorem gammaStep_continuous {g : ℝ} (hg : 0 < g) : Continuous (gammaStep g) := by
  have hp : 0 < 1 / g := by positivity
  unfold gammaStep
  refine Continuous.if_le (continuous_id.rpow_const (fun _ => Or.inr hp.le)) continuous_id
    continuous_const continuous_id ?_
  intro x hx; rw [← hx]; exact Real.zero_rpow hp.ne'

/-- 1/γ undoes γ, on the whole line. -/
theorem gammaStep_inv {g : ℝ} (hg : 0 < g) (v : ℝ) : gammaStep (1 / g) (gammaStep g v) = v := by
  unfold gammaStep
  by_cases hv : 0 ≤ v
  · rw [if_pos hv, if_pos (Real.rpow_nonneg hv _), ← Real.rpow_mul hv]
    field_simp; exact Real.rpow_one v
  · rw [if_neg hv, if_neg hv]

/-! ## smoothstep (the band, tone and skin weights) -/

noncomputable def smoothstep (a b x : ℝ) : ℝ :=
  if x ≤ a then 0 else if b ≤ x then 1 else
    ((x - a) / (b - a)) * ((x - a) / (b - a)) * (3 - 2 * ((x - a) / (b - a)))

theorem smoothstep_mem {a b : ℝ} (hab : a < b) (x : ℝ) : 0 ≤ smoothstep a b x ∧ smoothstep a b x ≤ 1 := by
  unfold smoothstep
  split_ifs with h1 h2
  · simp
  · simp
  · push_neg at h1 h2
    have ht0 : 0 ≤ (x - a) / (b - a) := div_nonneg (by linarith) (by linarith)
    have ht1 : (x - a) / (b - a) ≤ 1 := (div_le_one (by linarith)).mpr (by linarith)
    set t := (x - a) / (b - a)
    constructor
    · have : 0 ≤ 3 - 2 * t := by linarith
      positivity
    · nlinarith [mul_nonneg (sq_nonneg (1 - t)) (by linarith : (0:ℝ) ≤ 1 + 2 * t)]

/-- The core t²(3 − 2t) increases on [0, 1]. -/
theorem smooth_core_mono {s t : ℝ} (h0 : 0 ≤ t) (hts : t ≤ s) (h1 : s ≤ 1) :
    t * t * (3 - 2 * t) ≤ s * s * (3 - 2 * s) := by
  nlinarith [mul_nonneg (sub_nonneg.mpr hts) (mul_nonneg h0 (sub_nonneg.mpr h1)),
    mul_nonneg (sub_nonneg.mpr hts) (mul_nonneg (le_trans h0 hts) (sub_nonneg.mpr h1)),
    mul_nonneg (sub_nonneg.mpr hts) (mul_nonneg h0 (by linarith : (0:ℝ) ≤ 1 - t)),
    mul_nonneg (sub_nonneg.mpr hts) (sub_nonneg.mpr hts)]

/-! ## Vibrance (apply_vibrance): factor 1 + amount·(1 − s)·(1 − skin·w)

amount ∈ [−1, 1] and skin_protection ∈ [0, 1] (validated), s the HSV saturation
of the in-gamut copy ∈ [0, 1], w = skin_weight ∈ [0, 1] (smoothstep_mem). -/

theorem vibrance_factor {amount s skin sw : ℝ} (ha : -1 ≤ amount) (ha' : amount ≤ 1)
    (hs : 0 ≤ s) (hs' : s ≤ 1) (hk : 0 ≤ skin) (hk' : skin ≤ 1) (hw : 0 ≤ sw) (hw' : sw ≤ 1) :
    0 ≤ 1 + amount * (1 - s) * (1 - skin * sw) ∧ 1 + amount * (1 - s) * (1 - skin * sw) ≤ 2 := by
  have h1 : 0 ≤ (1 - s) * (1 - skin * sw) := mul_nonneg (by linarith) (by nlinarith)
  have h2 : (1 - s) * (1 - skin * sw) ≤ 1 := by nlinarith [mul_nonneg hk hw]
  constructor <;> nlinarith

/-! ## HSV (hsv_to_rgb): a sector's triple is a permutation of (c + m, x + m, m)
with c = v·s, m = v − c, x ∈ [0, c]. -/

/-- Every channel lies in [v(1 − s), v]; the largest is v and the least v(1 − s).
    So a hue rotation keeps HSV's S and V, and **an HSV saturation past 1** (HSL
    bands' s·(1 + a·w), the saturation curves) **writes a channel below 0**, which no
    colour has in PixlRGB (Space.range_inside). -/
theorem hsv_channels {v s x : ℝ} (hx0 : 0 ≤ x) (hx1 : x ≤ v * s) :
    (v - v * s ≤ x + (v - v * s) ∧ x + (v - v * s) ≤ v) ∧ (v * s + (v - v * s) = v) := by
  refine ⟨⟨by linarith, by linarith⟩, by ring⟩

theorem hsv_least_negative {v s : ℝ} (hv : 0 < v) (hs : 1 < s) : v - v * s < 0 := by nlinarith

/-! ## HSL bands (band_adjust_at): piecewise-linear between centres, wrapping at 360 -/

def centres : Fin 9 → ℝ := ![0, 30, 60, 120, 180, 240, 275, 315, 360]

noncomputable def seg (a : Fin 9 → ℝ) (i : Fin 8) (h : ℝ) : ℝ :=
  a i.castSucc + (a i.succ - a i.castSucc) * ((h - centres i.castSucc) / (centres i.succ - centres i.castSucc))

theorem centres_strict : ∀ i : Fin 8, centres i.castSucc < centres i.succ := by
  intro i; fin_cases i <;> simp [centres] <;> norm_num

/-- Each segment starts on its band and ends on the next, so the blend is
    continuous; band 8 is band 0 again (the code's j = (i + 1) % 8), so it wraps. -/
theorem seg_ends (a : Fin 9 → ℝ) (i : Fin 8) :
    seg a i (centres i.castSucc) = a i.castSucc ∧ seg a i (centres i.succ) = a i.succ := by
  have hne : centres i.succ - centres i.castSucc ≠ 0 := (sub_pos.mpr (centres_strict i)).ne'
  constructor
  · simp [seg]
  · simp only [seg]; rw [div_self hne]; ring

/-! ## Curves' refine (luminance_move at r = 0): v ↦ f(0) + v·(f(y) − f(0))/y -/

/-- The luminance-ratio move puts luminance exactly on f(y) (for y above the
    1e-6 floor the code holds it at). -/
theorem refine_lum (hw : w 0 + w 1 + w 2 = 1) (f : ℝ → ℝ) (v : Fin 3 → ℝ) (hy : lum w v ≠ 0) :
    lum w (fun i => f 0 + v i * ((f (lum w v) - f 0) / lum w v)) = f (lum w v) := by
  have e : ∀ c : ℝ, lum w (fun i => f 0 + v i * c) = f 0 + lum w v * c := by
    intro c; simp only [lum]; linear_combination f 0 * hw
  rw [e]; field_simp; ring

/-! ## The monotone spline (Spline::new, Fritsch–Carlson)

On a segment with secant Δ > 0 and tangents αΔ, βΔ, the Hermite cubic's slope is
Δ·g(t). Spline::new sets α, β ≥ 0 and rescales so α² + β² ≤ 9, hence α, β ≤ 3. -/

def g (α β t : ℝ) : ℝ := 6 * t * (1 - t) + α * ((1 - t) * (1 - 3 * t)) + β * (t * (3 * t - 2))

/-- **A monotone curve stays monotone**: g ≥ 0 on [0, 1] for α, β ∈ [0, 3]. -/
theorem fc_monotone {α β t : ℝ} (ha : 0 ≤ α) (ha3 : α ≤ 3) (hb : 0 ≤ β) (hb3 : β ≤ 3)
    (ht0 : 0 ≤ t) (ht1 : t ≤ 1) : 0 ≤ g α β t := by
  unfold g
  set A := (1 - t) * (1 - 3 * t)
  set B := t * (3 * t - 2)
  have hA : 3 * min A 0 ≤ α * A := by
    rcases le_total 0 A with h | h
    · rw [min_eq_right h]; nlinarith [mul_nonneg ha h]
    · rw [min_eq_left h]; nlinarith
  have hB : 3 * min B 0 ≤ β * B := by
    rcases le_total 0 B with h | h
    · rw [min_eq_right h]; nlinarith [mul_nonneg hb h]
    · rw [min_eq_left h]; nlinarith
  have key : 0 ≤ 6 * t * (1 - t) + 3 * min A 0 + 3 * min B 0 := by
    rcases le_total 0 A with h1 | h1 <;> rcases le_total 0 B with h2 | h2
    · rw [min_eq_right h1, min_eq_right h2]; nlinarith
    · rw [min_eq_right h1, min_eq_left h2]; simp only [B]; nlinarith [sq_nonneg t]
    · rw [min_eq_left h1, min_eq_right h2]; simp only [A]; nlinarith [sq_nonneg (1 - t)]
    · rw [min_eq_left h1, min_eq_left h2]; simp only [A, B]; nlinarith [sq_nonneg (2 * t - 1)]
  linarith

theorem circle_in_box {α β : ℝ} (ha : 0 ≤ α) (hb : 0 ≤ β) (h : α ^ 2 + β ^ 2 ≤ 9) : α ≤ 3 ∧ β ≤ 3 := by
  constructor <;> nlinarith [sq_nonneg α, sq_nonneg β]

/-- The boundary case is tight: α = 3 + δ, β = 0 dips below 0 near t = 1, so a
    rescale that rounds up past the circle can break monotonicity by a rounding. -/
theorem fc_tight {δ : ℝ} (hδ : 0 < δ) (hδ1 : δ < 1) : g (3 + δ) 0 (1 - δ / 3) < 0 := by
  unfold g; nlinarith [mul_pos hδ hδ, mul_pos (mul_pos hδ hδ) hδ]

/-! ## White balance (bradford, white_balance_matrix) -/

open Matrix

/-- B⁻¹·diag(d/s)·B with s = B·from, d = B·to. -/
noncomputable def adapt (B : Matrix (Fin 3) (Fin 3) ℝ) (s d : Fin 3 → ℝ) : Matrix (Fin 3) (Fin 3) ℝ :=
  B⁻¹ * (diagonal (fun i => d i / s i) * B)

/-- **The named white goes exactly to the target white.** -/
theorem adapt_maps (B : Matrix (Fin 3) (Fin 3) ℝ) (hB : IsUnit B.det) (src dst : Fin 3 → ℝ)
    (hs : ∀ i, (B *ᵥ src) i ≠ 0) : adapt B (B *ᵥ src) (B *ᵥ dst) *ᵥ src = dst := by
  unfold adapt
  rw [← mulVec_mulVec, ← mulVec_mulVec]
  have : (diagonal fun i => (B *ᵥ dst) i / (B *ᵥ src) i) *ᵥ (B *ᵥ src) = B *ᵥ dst := by
    funext i; rw [mulVec_diagonal]; exact div_mul_cancel₀ _ (hs i)
  rw [this, mulVec_mulVec, nonsing_inv_mul B hB, one_mulVec]

/-- Same white in and out: the identity (the code's 6504 K / tint 0 pair). -/
theorem adapt_self (B : Matrix (Fin 3) (Fin 3) ℝ) (hB : IsUnit B.det) (s : Fin 3 → ℝ) (hs : ∀ i, s i ≠ 0) :
    adapt B s s = 1 := by
  unfold adapt
  have : diagonal (fun i => s i / s i) = (1 : Matrix (Fin 3) (Fin 3) ℝ) := by
    rw [← diagonal_one]; congr 1; funext i; exact div_self (hs i)
  rw [this, Matrix.one_mul, nonsing_inv_mul B hB]

/-- Two adaptations are one: a → b → c is a → c. -/
theorem adapt_comp (B : Matrix (Fin 3) (Fin 3) ℝ) (hB : IsUnit B.det) (a b c : Fin 3 → ℝ)
    (hb : ∀ i, b i ≠ 0) : adapt B b c * adapt B a b = adapt B a c := by
  unfold adapt
  have hBB : B * B⁻¹ = 1 := mul_nonsing_inv B hB
  have hd : diagonal (fun i => c i / b i) * diagonal (fun i => b i / a i) = diagonal (fun i => c i / a i) := by
    rw [diagonal_mul_diagonal]; congr 1; funext i
    rcases eq_or_ne (a i) 0 with h | h
    · simp [h]
    · field_simp [hb i]
  calc B⁻¹ * (diagonal (fun i => c i / b i) * B) * (B⁻¹ * (diagonal (fun i => b i / a i) * B))
      = B⁻¹ * (diagonal (fun i => c i / b i) * (B * B⁻¹) * (diagonal (fun i => b i / a i) * B)) := by
        simp only [Matrix.mul_assoc]
    _ = B⁻¹ * (diagonal (fun i => c i / a i) * B) := by
        rw [hBB, Matrix.mul_one, ← Matrix.mul_assoc (diagonal fun i => c i / b i), hd]

end PixlRGB.Grade
