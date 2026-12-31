import Mathlib

/-!
# The curves: transfer, tone maps, gamut compression (exact real arithmetic)

Each definition transcribes the Rust it names. Rust evaluates in f32/f64; these
are statements about the functions the code approximates, so they settle shape
(monotone, bounded, invertible, identity where stated), not rounding.
-/

namespace PixlRGB.Curves

open Real

/-! ## The integer form's curve: V = L^(1/γ), γ = 144179/65536 (pixlrgb::INTEGER_GAMMA) -/

noncomputable def gamma : ℝ := 144179 / 65536
noncomputable def encode (L : ℝ) : ℝ := L ^ (1 / gamma)
noncomputable def decode (V : ℝ) : ℝ := V ^ gamma

theorem gamma_gt_one : 1 < gamma := by norm_num [gamma]
theorem gamma_pos : 0 < gamma := by norm_num [gamma]

theorem encode_strictMonoOn : StrictMonoOn encode (Set.Ici 0) := fun a ha b _ hab =>
  Real.rpow_lt_rpow ha hab (by have := gamma_pos; positivity)

theorem encode_continuous : Continuous encode :=
  Real.continuous_rpow_const (by have := gamma_pos; positivity)

theorem decode_encode {L : ℝ} (h : 0 ≤ L) : decode (encode L) = L := by
  unfold decode encode
  rw [← Real.rpow_mul h, one_div, inv_mul_cancel₀ gamma_pos.ne', Real.rpow_one]

theorem encode_decode {V : ℝ} (h : 0 ≤ V) : encode (decode V) = V := by
  unfold decode encode
  rw [← Real.rpow_mul h, one_div, mul_inv_cancel₀ gamma_pos.ne', Real.rpow_one]

theorem encode_unit {L : ℝ} (h0 : 0 ≤ L) (h1 : L ≤ 1) : 0 ≤ encode L ∧ encode L ≤ 1 :=
  ⟨Real.rpow_nonneg h0 _, Real.rpow_le_one h0 h1 (by have := gamma_pos; positivity)⟩

/-- The curve's slope is unbounded at black: for every K there is a light in (0, 1]
    where encode L > K · L. No constant bounds how far it moves a dark value, so an
    error bound through it must be relative (or start above black). -/
theorem encode_not_lipschitz (K : ℝ) : ∃ L, 0 < L ∧ L ≤ 1 ∧ K * L < encode L := by
  set e := 1 - 1 / gamma with he
  have he0 : 0 < e := by have := gamma_gt_one; rw [he, sub_pos, div_lt_one gamma_pos]; exact this
  by_cases hK : 2 * K ≤ 1
  · refine ⟨1, one_pos, le_rfl, ?_⟩
    simp only [encode, Real.one_rpow]; linarith
  · push Not at hK
    have hK0 : 0 < 2 * K := by linarith
    refine ⟨(2 * K) ^ (-(1 / e)), Real.rpow_pos_of_pos hK0 _, ?_, ?_⟩
    · exact Real.rpow_le_one_of_one_le_of_nonpos hK.le (by have := he0; simp only [neg_nonpos]; positivity)
    · set L := (2 * K) ^ (-(1 / e))
      have hL : 0 < L := Real.rpow_pos_of_pos hK0 _
      have split : encode L = L * L ^ (-e) := by
        have hx : 1 / gamma = 1 + -e := by rw [he]; ring
        unfold encode
        rw [hx, Real.rpow_add hL, Real.rpow_one]
      have hLe : L ^ (-e) = 2 * K := by
        simp only [L]
        rw [← Real.rpow_mul hK0.le]
        rw [show -(1 / e) * -e = 1 by field_simp]
        exact Real.rpow_one _
      rw [split, hLe]; nlinarith

/-! ## Reinhard (hdr::Curve::at, Reinhard): f(x) = x (1 + x / w²) / (1 + x) -/

noncomputable def reinhard (w2 x : ℝ) : ℝ := x * (1 + x / w2) / (1 + x)

theorem reinhard_strictMonoOn {w2 : ℝ} (hw : 0 < w2) :
    StrictMonoOn (reinhard w2) (Set.Ici 0) := by
  intro a ha b hb hab
  simp only [Set.mem_Ici] at ha hb
  unfold reinhard
  rw [div_lt_div_iff₀ (by linarith) (by linarith)]
  have key : b * (1 + b / w2) * (1 + a) - a * (1 + a / w2) * (1 + b)
      = (b - a) * (1 + (a + b + a * b) / w2) := by field_simp; ring
  have : 0 < (b - a) * (1 + (a + b + a * b) / w2) :=
    mul_pos (by linarith) (by positivity)
  linarith

/-- The source peak lands exactly on the target's white. -/
theorem reinhard_white {w : ℝ} (hw : 0 < w) : reinhard (w * w) w = 1 := by
  unfold reinhard; field_simp; ring

theorem reinhard_zero (w2 : ℝ) : reinhard w2 0 = 0 := by simp [reinhard]

/-! ## Hable (hdr::hable): the Uncharted 2 curve -/

noncomputable def hable (x : ℝ) : ℝ :=
  (x * (0.15 * x + 0.10 * 0.50) + 0.20 * 0.02) / (x * (0.15 * x + 0.50) + 0.20 * 0.30)
    - 0.02 / 0.30

theorem hable_zero : hable 0 = 0 := by norm_num [hable]

/-- Strictly increasing on [0, ∞): N(b)D(a) − N(a)D(b) factors as (b − a) times a
    polynomial with positive coefficients, A·B(1−C)·ab + A·D(F−E)·(a+b) + B·D(CF−E). -/
theorem hable_strictMonoOn : StrictMonoOn hable (Set.Ici 0) := by
  intro a ha b hb hab
  simp only [Set.mem_Ici] at ha hb
  unfold hable
  apply sub_lt_sub_right
  have da : 0 < a * (0.15 * a + 0.50) + 0.20 * 0.30 := by positivity
  have db : 0 < b * (0.15 * b + 0.50) + 0.20 * 0.30 := by positivity
  rw [div_lt_div_iff₀ da db]
  have key : (b * (0.15 * b + 0.10 * 0.50) + 0.20 * 0.02) * (a * (0.15 * a + 0.50) + 0.20 * 0.30)
      - (a * (0.15 * a + 0.10 * 0.50) + 0.20 * 0.02) * (b * (0.15 * b + 0.50) + 0.20 * 0.30)
      = (b - a) * (0.0675 * (a * b) + 0.0084 * (a + b) + 0.001) := by ring
  have : 0 < (b - a) * (0.0675 * (a * b) + 0.0084 * (a + b) + 0.001) :=
    mul_pos (by linarith) (by positivity)
  linarith

/-! ## BT.2390's knee (hdr::bt2390): a Hermite spline from ks to the target peak m -/

/-- The spline as the code writes it, with ks = 1.5 m − 0.5. -/
noncomputable def hermite (m t : ℝ) : ℝ :=
  (2 * t ^ 3 - 3 * t ^ 2 + 1) * (1.5 * m - 0.5) + (t ^ 3 - 2 * t ^ 2 + t) * (1 - (1.5 * m - 0.5))
    + (-2 * t ^ 3 + 3 * t ^ 2) * m

/-- It collapses to ks + Δ (1 − (1 − t)³), Δ = (1 − m)/2: its derivative is
    3Δ(1 − t)², zero only at t = 1. The tangents sit exactly on Fritsch–Carlson's
    α² + β² = 9 boundary (α = 3, β = 0). -/
theorem hermite_closed (m t : ℝ) :
    hermite m t = (1.5 * m - 0.5) + (1 - m) / 2 * (1 - (1 - t) ^ 3) := by
  unfold hermite; ring

theorem hermite_hasDerivAt (m t : ℝ) :
    HasDerivAt (hermite m) (3 * ((1 - m) / 2) * (1 - t) ^ 2) t := by
  have h1 : HasDerivAt (fun t : ℝ => 1 - t) (-1) t := by
    simpa using (hasDerivAt_id t).const_sub 1
  have h4 := ((h1.pow 3).const_sub 1).const_mul ((1 - m) / 2) |>.const_add (1.5 * m - 0.5)
  have e : hermite m = fun t => (1.5 * m - 0.5) + (1 - m) / 2 * (1 - (1 - t) ^ 3) :=
    funext (hermite_closed m)
  rw [e]
  convert h4 using 1
  norm_num
  ring

/-- Slope at the knee = 1 − ks: it continues the identity below ks with slope 1
    (in e₁, after dividing by the 1 − ks of t = (e₁ − ks)/(1 − ks)). -/
theorem hermite_slope_at_knee (m : ℝ) : 3 * ((1 - m) / 2) * (1 - 0) ^ 2 = 1 - (1.5 * m - 0.5) := by
  ring

theorem hermite_ends (m : ℝ) : hermite m 0 = 1.5 * m - 0.5 ∧ hermite m 1 = m := by
  constructor <;> (rw [hermite_closed]; ring)

theorem hermite_strictMono {m : ℝ} (hm : m < 1) : StrictMono (hermite m) := by
  intro a b hab
  rw [hermite_closed, hermite_closed]
  have : (1 - b) ^ 3 < (1 - a) ^ 3 := Odd.strictMono_pow (by decide) (by linarith)
  have hd : 0 < (1 - m) / 2 := by linarith
  nlinarith

/-- The whole EETF on e₁ = e / src_max: identity below ks, the spline above. -/
noncomputable def eetf (m e1 : ℝ) : ℝ :=
  if e1 < 1.5 * m - 0.5 then e1 else hermite m ((e1 - (1.5 * m - 0.5)) / (1 - (1.5 * m - 0.5)))

/-- Strictly increasing whenever the target is below the source (m < 1): no
    solarisation anywhere, including above the source peak. -/
theorem eetf_strictMono {m : ℝ} (hm : m < 1) : StrictMono (eetf m) := by
  set ks := 1.5 * m - 0.5 with hks
  have hden : 0 < 1 - ks := by rw [hks]; linarith
  intro a b hab
  unfold eetf
  rw [← hks]
  by_cases ha : a < ks <;> by_cases hb : b < ks
  · simp [ha, hb, hab]
  · simp only [ha, hb, ite_true, ite_false]
    have h0 : hermite m 0 = ks := (hermite_ends m).1
    have : hermite m 0 ≤ hermite m ((b - ks) / (1 - ks)) :=
      (hermite_strictMono hm).monotone (div_nonneg (by linarith) hden.le)
    linarith
  · exact (ha (hab.trans hb)).elim
  · simp only [ha, hb, ite_false]
    exact hermite_strictMono hm (div_lt_div_of_pos_right (by linarith) hden)

/-! ## The display gamut compressor's knee (hdr::compress_gamut, KNEE = 0.8)

g(r) = K + (1 − K)(1 − e^{−(r − K)/(1 − K)}) for r > K, identity below. -/

noncomputable def knee (K r : ℝ) : ℝ := K + (1 - K) * (1 - Real.exp (-(r - K) / (1 - K)))

variable {K : ℝ}

theorem knee_at : knee K K = K := by simp [knee]

theorem knee_strictMono (hK : K < 1) : StrictMono (knee K) := by
  intro a b hab
  unfold knee
  have h1 : 0 < 1 - K := by linarith
  have : Real.exp (-(b - K) / (1 - K)) < Real.exp (-(a - K) / (1 - K)) :=
    Real.exp_lt_exp.mpr (div_lt_div_of_pos_right (by linarith) h1)
  nlinarith

/-- Never reaches 1: a compressed channel stays strictly inside the cube. -/
theorem knee_lt_one (hK : K < 1) (r : ℝ) : knee K r < 1 := by
  unfold knee
  have h1 : 0 < 1 - K := by linarith
  have := Real.exp_pos (-(r - K) / (1 - K))
  nlinarith

/-- Compression only shrinks: K < g(r) < r for r > K. -/
theorem knee_between (hK : K < 1) {r : ℝ} (hr : K < r) : K < knee K r ∧ knee K r < r := by
  have h1 : 0 < 1 - K := by linarith
  constructor
  · have := knee_strictMono hK hr; rwa [knee_at] at this
  · unfold knee
    set u := (r - K) / (1 - K) with hu
    have hu0 : 0 < u := div_pos (by linarith) h1
    have hexp : 1 - u < Real.exp (-u) := by
      have := Real.add_one_lt_exp (x := -u) (by linarith); linarith
    have e : -(r - K) / (1 - K) = -u := by rw [hu, neg_div]
    rw [e]
    have : (1 - K) * (1 - Real.exp (-u)) < (1 - K) * u := mul_lt_mul_of_pos_left (by linarith) h1
    have : (1 - K) * u = r - K := by rw [hu]; field_simp
    linarith

/-- The inverse: exact round trip, so the compression is lossless before the clamp. -/
noncomputable def kneeInv (K y : ℝ) : ℝ := K - (1 - K) * Real.log (1 - (y - K) / (1 - K))

theorem kneeInv_knee (hK : K < 1) (r : ℝ) : kneeInv K (knee K r) = r := by
  have h1 : (1 - K) ≠ 0 := by linarith
  unfold kneeInv knee
  have : 1 - (K + (1 - K) * (1 - Real.exp (-(r - K) / (1 - K))) - K) / (1 - K)
      = Real.exp (-(r - K) / (1 - K)) := by field_simp; ring
  rw [this, Real.log_exp]; field_simp; ring

theorem knee_kneeInv (hK : K < 1) {y : ℝ} (hy : y < 1) : knee K (kneeInv K y) = y := by
  have h1 : 0 < 1 - K := by linarith
  have hpos : 0 < 1 - (y - K) / (1 - K) := by
    rw [sub_pos, div_lt_one h1]; linarith
  unfold kneeInv knee
  have : -(K - (1 - K) * Real.log (1 - (y - K) / (1 - K)) - K) / (1 - K)
      = Real.log (1 - (y - K) / (1 - K)) := by field_simp; ring
  rw [this, Real.exp_log hpos]; field_simp; ring

/-- Slope 1 at the knee: the join with the identity below is C¹. -/
theorem knee_hasDerivAt (hK : K < 1) : HasDerivAt (knee K) 1 K := by
  have h1 : (1 - K) ≠ 0 := by linarith
  have hlin : HasDerivAt (fun r => -(r - K) / (1 - K)) (-1 / (1 - K)) K := by
    have := ((hasDerivAt_id K).sub_const K).neg.div_const (1 - K)
    simpa using this
  have := ((hlin.exp).const_sub 1).const_mul (1 - K) |>.const_add K
  have e : knee K = fun r => K + (1 - K) * (1 - Real.exp (-(r - K) / (1 - K))) := rfl
  rw [e]
  convert this using 1
  rw [sub_self, neg_zero, zero_div, Real.exp_zero]; field_simp

/-! ### The compressor on one pixel (exact arithmetic)

w: the output's luminance weights, summing to 1. y = w·c. For 0 < y < 1, each
channel's distance from y over its room (1 − y above, y below), r = the largest;
for r > K every channel moves to y + (c − y)·g(r)/r. -/

section Pixel
variable (w c : Fin 3 → ℝ)

noncomputable def lum : ℝ := ∑ i, w i * c i
noncomputable def room (i : Fin 3) : ℝ := if 0 < c i - lum w c then 1 - lum w c else lum w c
noncomputable def ratio (i : Fin 3) : ℝ := |c i - lum w c| / room w c i
noncomputable def reach : ℝ := max (max (ratio w c 0) (ratio w c 1)) (ratio w c 2)
noncomputable def compress (K : ℝ) : Fin 3 → ℝ :=
  if K < reach w c then fun i => lum w c + (c i - lum w c) * (knee K (reach w c) / reach w c)
  else c

variable {w c}

theorem ratio_le_reach (i : Fin 3) : ratio w c i ≤ reach w c := by
  unfold reach; fin_cases i <;> simp

/-- Luminance is kept exactly. -/
theorem compress_lum (hw : ∑ i, w i = 1) (K : ℝ) : lum w (compress w c K) = lum w c := by
  unfold compress
  split_ifs
  · simp only [lum, Fin.sum_univ_three] at hw ⊢
    linear_combination ((w 0 * c 0 + w 1 * c 1 + w 2 * c 2) *
      (1 - knee K (reach w c) / reach w c)) * hw
  · rfl

/-- At or below the knee every channel keeps its value. -/
theorem compress_core {K : ℝ} (h : reach w c ≤ K) : compress w c K = c := by
  simp [compress, not_lt.mpr h]

/-- Neutrals never move (and so never pick up a hue). -/
theorem compress_neutral (hw : ∑ i, w i = 1) {K : ℝ} (hK : 0 ≤ K) (hn : ∀ i, c i = c 0) :
    compress w c K = c := by
  have hl : lum w c = c 0 := by
    simp only [lum, Fin.sum_univ_three] at hw ⊢
    rw [hn 1, hn 2]; linear_combination c 0 * hw
  apply compress_core
  have : ∀ i, ratio w c i = 0 := by intro i; simp [ratio, hl, hn i]
  simp [reach, this, hK]

/-- **Closure**: for 0 < y < 1 and 0 ≤ K < 1, every channel lands strictly inside
    (0, 1), whether it moved or not; the clamp that follows is a no-op. -/
theorem compress_inside {K : ℝ} (hK0 : 0 ≤ K) (hK : K < 1) (hy0 : 0 < lum w c)
    (hy1 : lum w c < 1) (i : Fin 3) :
    0 < compress w c K i ∧ compress w c K i < 1 := by
  set y := lum w c with hy
  have hroom : 0 < room w c i := by unfold room; split_ifs <;> linarith
  have hd : |c i - y| ≤ reach w c * room w c i := by
    have := ratio_le_reach (w := w) (c := c) i
    unfold ratio at this
    rwa [div_le_iff₀ hroom] at this
  -- the scaled distance s·|c − y| is at most (s·r)·room < room
  have key : ∀ s, 0 ≤ s → s * reach w c < 1 →
      0 < y + (c i - y) * s ∧ y + (c i - y) * s < 1 := by
    intro s hs hsr
    have hb : |(c i - y) * s| < room w c i := by
      rw [abs_mul, abs_of_nonneg hs]
      calc |c i - y| * s ≤ reach w c * room w c i * s := mul_le_mul_of_nonneg_right hd hs
        _ = (s * reach w c) * room w c i := by ring
        _ < 1 * room w c i := mul_lt_mul_of_pos_right hsr hroom
        _ = room w c i := one_mul _
    unfold room at hb
    split_ifs at hb with hpos
    · have := abs_lt.mp hb
      have hs' : 0 ≤ (c i - y) * s := mul_nonneg hpos.le hs
      constructor <;> linarith
    · have := abs_lt.mp hb
      have hs' : (c i - y) * s ≤ 0 := mul_nonpos_of_nonpos_of_nonneg (not_lt.mp hpos) hs
      constructor <;> linarith
  unfold compress
  split_ifs with hr
  · have hr0 : 0 < reach w c := lt_of_le_of_lt hK0 hr
    have hg := knee_between hK hr
    have hs : 0 ≤ knee K (reach w c) / reach w c := div_nonneg (by linarith [hg.1]) hr0.le
    have hsr : knee K (reach w c) / reach w c * reach w c < 1 := by
      rw [div_mul_cancel₀ _ hr0.ne']; exact knee_lt_one hK _
    exact key _ hs hsr
  · have := key 1 zero_le_one (by rw [one_mul]; linarith [not_lt.mp hr])
    simpa using this

end Pixel

/-! ## The master's compressor (master::Compression::map): ACES RGC's power curve

f(r) = k + s · h((r − k)/s), h(x) = x / (1 + x^p)^(1/p), p = GAMUT_POWER = 1.2. -/

noncomputable def h (p x : ℝ) : ℝ := x / (1 + x ^ p) ^ (1 / p)

theorem h_eq {p x : ℝ} (hp : 0 < p) (hx : 0 ≤ x) :
    h p x = (x ^ p / (1 + x ^ p)) ^ (1 / p) := by
  have h1 : 0 ≤ x ^ p := Real.rpow_nonneg hx p
  rw [h, Real.div_rpow h1 (by positivity), ← Real.rpow_mul hx, mul_one_div_cancel hp.ne',
    Real.rpow_one]

theorem h_strictMonoOn {p : ℝ} (hp : 0 < p) : StrictMonoOn (h p) (Set.Ici 0) := by
  intro a ha b hb hab
  simp only [Set.mem_Ici] at ha hb
  rw [h_eq hp ha, h_eq hp hb]
  apply Real.rpow_lt_rpow (by positivity)
  · have hpa : a ^ p < b ^ p := Real.rpow_lt_rpow ha hab hp
    have h1 : 0 ≤ a ^ p := Real.rpow_nonneg ha p
    rw [div_lt_div_iff₀ (by positivity) (by positivity)]
    nlinarith
  · positivity

theorem h_lt_one {p x : ℝ} (hp : 0 < p) (hx : 0 ≤ x) : h p x < 1 := by
  rw [h_eq hp hx]
  have h1 : 0 ≤ x ^ p := Real.rpow_nonneg hx p
  exact Real.rpow_lt_one (by positivity) (by rw [div_lt_one (by positivity)]; linarith)
    (by positivity)

/-- The inverse, so the master's compression is invertible on [k, k + s). -/
noncomputable def hInv (p y : ℝ) : ℝ := y / (1 - y ^ p) ^ (1 / p)

theorem h_hInv {p y : ℝ} (hp : 0 < p) (hy0 : 0 ≤ y) (hy1 : y < 1) : h p (hInv p y) = y := by
  have hyp : y ^ p < 1 := Real.rpow_lt_one hy0 hy1 hp
  have hyp0 : 0 ≤ y ^ p := Real.rpow_nonneg hy0 p
  have hq : 0 < 1 - y ^ p := by linarith
  have hx0 : 0 ≤ hInv p y := div_nonneg hy0 (by positivity)
  rw [h_eq hp hx0]
  have hxp : hInv p y ^ p = y ^ p / (1 - y ^ p) := by
    unfold hInv
    rw [Real.div_rpow hy0 (by positivity), ← Real.rpow_mul hq.le, one_div_mul_cancel hp.ne',
      Real.rpow_one]
  rw [hxp]
  have : y ^ p / (1 - y ^ p) / (1 + y ^ p / (1 - y ^ p)) = y ^ p := by
    field_simp; ring
  rw [this, ← Real.rpow_mul hy0, mul_one_div_cancel hp.ne', Real.rpow_one]

noncomputable def master (k s p r : ℝ) : ℝ := if r ≤ k then r else k + s * h p ((r - k) / s)

/-- Monotone everywhere and continuous at the knee; below it, the identity. -/
theorem h_pos {p x : ℝ} (hx : 0 < x) : 0 < h p x := by
  unfold h
  exact div_pos hx (Real.rpow_pos_of_pos (by linarith [Real.rpow_pos_of_pos hx p]) _)

theorem master_strictMono {k s p : ℝ} (hs : 0 < s) (hp : 0 < p) : StrictMono (master k s p) := by
  intro a b hab
  unfold master
  by_cases ha : a ≤ k <;> by_cases hb : b ≤ k
  · simp [ha, hb, hab]
  · simp only [ha, hb, ite_true, ite_false]
    have hx : 0 < (b - k) / s := div_pos (by linarith [not_le.mp hb]) hs
    have := mul_pos hs (h_pos (p := p) hx)
    linarith
  · exact absurd (le_trans hab.le hb) ha
  · simp only [ha, hb, ite_false]
    have hxa : 0 ≤ (a - k) / s := div_nonneg (by linarith [not_le.mp ha]) hs.le
    have hxb : 0 ≤ (b - k) / s := div_nonneg (by linarith [not_le.mp hb]) hs.le
    have hlt : (a - k) / s < (b - k) / s := div_lt_div_of_pos_right (by linarith) hs
    have := mul_lt_mul_of_pos_left (h_strictMonoOn hp hxa hxb hlt) hs
    linarith

theorem master_lt {k s p r : ℝ} (hs : 0 < s) (hp : 0 < p) (hr : k < r) :
    master k s p r < k + s := by
  unfold master
  simp only [not_le.mpr hr, ite_false]
  have hx : 0 ≤ (r - k) / s := div_nonneg (by linarith) hs.le
  have := mul_lt_mul_of_pos_left (h_lt_one hp hx) hs
  linarith

/-- With the scale the code computes (Compression::new), the picture's reach R lands
    exactly on the boundary 1. -/
theorem master_reach_lands_on_one {k R p : ℝ} (hk : k < 1) (hR : 1 < R) (hp : 0 < p) :
    master k ((R - k) / (((1 - k) / (R - k)) ^ (-p) - 1) ^ (1 / p)) p R = 1 := by
  have hRk : 0 < R - k := by linarith
  set u := (1 - k) / (R - k) with hu
  have hu0 : 0 < u := div_pos (by linarith) hRk
  have hu1 : u < 1 := by rw [hu, div_lt_one hRk]; linarith
  have hup : 1 < u ^ (-p) := Real.one_lt_rpow_of_pos_of_lt_one_of_neg hu0 hu1 (by linarith)
  set B := u ^ (-p) - 1 with hB
  have hB0 : 0 < B := by linarith
  have hQ : 0 < B ^ (1 / p) := Real.rpow_pos_of_pos hB0 _
  have hx : (R - k) / ((R - k) / B ^ (1 / p)) = B ^ (1 / p) := by field_simp
  unfold master
  simp only [show ¬ (R ≤ k) by linarith, ite_false]
  rw [hx, h_eq hp hQ.le]
  have hxp : (B ^ (1 / p)) ^ p = B := by
    rw [← Real.rpow_mul hB0.le, one_div_mul_cancel hp.ne', Real.rpow_one]
  rw [hxp, Real.div_rpow hB0.le (by linarith)]
  have h1 : 1 + B = u ^ (-p) := by rw [hB]; ring
  rw [h1, ← Real.rpow_mul hu0.le, show -p * (1 / p) = -1 by field_simp, Real.rpow_neg_one]
  rw [hu]
  field_simp
  ring

/-- master::gamut_knee keeps the knee below 1 (so the zone [k, R] is never empty). -/
theorem gamut_knee_lt_one {R w : ℝ} (hR : 1 < R) (hw : 0 < w) :
    1 - w * (1 - Real.exp (-(R - 1) / w)) < 1 := by
  have : Real.exp (-(R - 1) / w) < 1 := (Real.exp_lt_exp.mpr (div_neg_of_neg_of_pos (by linarith) hw)).trans_eq Real.exp_zero
  nlinarith

/-! ## PQ (SMPTE ST 2084; hdr::pq_inverse_eotf, hdr::pq_eotf), on Y = nits / 10000

The constants are the standard's exact dyadic fractions. -/

noncomputable def m1 : ℝ := 2610 / 16384
noncomputable def m2 : ℝ := 2523 / 4096 * 128
noncomputable def c1 : ℝ := 3424 / 4096
noncomputable def c2 : ℝ := 2413 / 4096 * 32
noncomputable def c3 : ℝ := 2392 / 4096 * 32

noncomputable def pqG (t : ℝ) : ℝ := (c1 + c2 * t) / (1 + c3 * t)
noncomputable def pqInv (Y : ℝ) : ℝ := pqG (Y ^ m1) ^ m2
noncomputable def pqEotf (e : ℝ) : ℝ :=
  (max (e ^ (1 / m2) - c1) 0 / (c2 - c3 * e ^ (1 / m2))) ^ (1 / m1)

theorem m1_pos : 0 < m1 := by norm_num [m1]
theorem m2_pos : 0 < m2 := by norm_num [m2]

/-- c₂ > c₁c₃: the rational part increases. -/
theorem pqG_strictMonoOn : StrictMonoOn pqG (Set.Ici 0) := by
  intro a ha b hb hab
  simp only [Set.mem_Ici] at ha hb
  unfold pqG
  have h3 : (0 : ℝ) < c3 := by norm_num [c3]
  rw [div_lt_div_iff₀ (by positivity) (by positivity)]
  have key : (c1 + c2 * b) * (1 + c3 * a) - (c1 + c2 * a) * (1 + c3 * b) = (c2 - c1 * c3) * (b - a) := by ring
  have : 0 < (c2 - c1 * c3) * (b - a) := mul_pos (by norm_num [c1, c2, c3]) (by linarith)
  linarith

theorem pqG_pos {t : ℝ} (ht : 0 ≤ t) : 0 < pqG t := by
  unfold pqG; have : (0 : ℝ) < c3 := by norm_num [c3]
  exact div_pos (by norm_num [c1, c2] at *; positivity) (by positivity)

/-- The inverse EOTF strictly increases with light. -/
theorem pqInv_strictMonoOn : StrictMonoOn pqInv (Set.Ici 0) := by
  intro a ha b hb hab
  simp only [Set.mem_Ici] at ha hb
  unfold pqInv
  have hta : 0 ≤ a ^ m1 := Real.rpow_nonneg ha _
  have htb : 0 ≤ b ^ m1 := Real.rpow_nonneg hb _
  have hlt : a ^ m1 < b ^ m1 := Real.rpow_lt_rpow ha hab m1_pos
  exact Real.rpow_lt_rpow (pqG_pos hta).le (pqG_strictMonoOn hta htb hlt) m2_pos

/-- White (10000 cd/m²) is signal 1, since c₁ + c₂ = 1 + c₃. -/
theorem pqInv_one : pqInv 1 = 1 := by
  unfold pqInv pqG; rw [Real.one_rpow]; norm_num [c1, c2, c3]

/-- **The pair round-trips**: pq_eotf (pq_inverse_eotf Y) = Y for every Y ≥ 0. -/
theorem pqEotf_pqInv {Y : ℝ} (hY : 0 ≤ Y) : pqEotf (pqInv Y) = Y := by
  set t := Y ^ m1 with ht
  have ht0 : 0 ≤ t := Real.rpow_nonneg hY _
  have h3 : (0 : ℝ) < c3 := by norm_num [c3]
  have hd : 0 < 1 + c3 * t := by positivity
  have hp : pqInv Y ^ (1 / m2) = pqG t := by
    unfold pqInv
    rw [← ht, ← Real.rpow_mul (pqG_pos ht0).le, mul_one_div_cancel m2_pos.ne', Real.rpow_one]
  have hnum : pqG t - c1 = (c2 - c1 * c3) * t / (1 + c3 * t) := by
    unfold pqG; field_simp; ring
  have hden : c2 - c3 * pqG t = (c2 - c1 * c3) / (1 + c3 * t) := by
    unfold pqG; field_simp; ring
  have hk : (0 : ℝ) < c2 - c1 * c3 := by norm_num [c1, c2, c3]
  unfold pqEotf
  rw [hp, hnum, hden, max_eq_left (by positivity)]
  have : (c2 - c1 * c3) * t / (1 + c3 * t) / ((c2 - c1 * c3) / (1 + c3 * t)) = t := by
    field_simp
  rw [this, ht, ← Real.rpow_mul hY, mul_one_div_cancel m1_pos.ne', Real.rpow_one]

/-! ## A tone map's per-pixel scale (hdr::Curve::scale, MaxRgb)

One factor k = f(s)/s for the whole pixel: every ratio between channels is kept
(hue and saturation in the linear sense), and the brightest channel lands on f(s). -/

theorem scale_keeps_ratios (px : Fin 3 → ℝ) {k : ℝ} (hk : k ≠ 0) (i j : Fin 3) :
    (px i * k) / (px j * k) = px i / px j := by
  rcases eq_or_ne (px j) 0 with h | h
  · simp [h]
  · field_simp

theorem scale_brightest {px : Fin 3 → ℝ} {f : ℝ → ℝ} {s : ℝ} (hs : 0 < s) (hf : 0 ≤ f s)
    (hmax : ∀ i, px i ≤ s) (i : Fin 3) : px i * (f s / s) ≤ f s ∧ s * (f s / s) = f s := by
  refine ⟨?_, by field_simp⟩
  calc px i * (f s / s) ≤ s * (f s / s) := mul_le_mul_of_nonneg_right (hmax i) (by positivity)
    _ = f s := by field_simp

end PixlRGB.Curves
