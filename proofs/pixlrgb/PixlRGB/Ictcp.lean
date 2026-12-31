import Mathlib
import PixlRGB.Space

/-!
# The master's path to white (master::Ictcp, master::boundary, master::Ictcp::hold)

BT.2100's ICtCp matrices (master::ICTCP_LMS, ICTCP_IPT, in 1/4096), exactly.
-/

namespace PixlRGB.Ictcp

open Matrix

set_option maxRecDepth 8000

def lmsInt : M3 := !![1688, 2146, 262; 683, 2951, 462; 99, 309, 3688]
def lms : M3 := lmsInt.map (· / 4096)
def ipt : M3 := (!![2048, 2048, 0; 6610, -13613, 7003; 17933, -17390, -543] : M3).map (· / 4096)

/-- Equal L′M′S′ is Ct = Cp = 0: IPT's first row is (½, ½, 0), its others sum to 0. -/
theorem ipt_neutral (p : ℚ) : ipt *ᵥ ![p, p, p] = ![p, 0, 0] := by
  funext i; fin_cases i <;> simp [ipt, mulVec, dotProduct, Fin.sum_univ_three] <;> ring

/-- LMS's rows each sum to 4096: a neutral's L = M = S. -/
theorem lms_neutral (r : ℚ) : lms *ᵥ ![r, r, r] = ![r, r, r] := by
  funext i; fin_cases i <;> simp [lms, lmsInt, mulVec, dotProduct, Fin.sum_univ_three] <;> ring

theorem ipt_inv : inv3 ipt * ipt = 1 := by decide +kernel
theorem lms_inv : inv3 lms * lms = 1 := by decide +kernel

theorem ipt_inv_neutral (I : ℚ) : inv3 ipt *ᵥ ![I, 0, 0] = ![I, I, I] := by
  rw [← ipt_neutral I, mulVec_mulVec, ipt_inv, one_mulVec]

theorem lms_inv_neutral (r : ℚ) : inv3 lms *ᵥ ![r, r, r] = ![r, r, r] := by
  conv_lhs => rw [← lms_neutral r]
  rw [mulVec_mulVec, lms_inv, one_mulVec]

/-- Rec.2020 → PixlRGB keeps white (both are D65). -/
theorem from2020_white : (Minv * rgbToXyz rec2020) *ᵥ ![1, 1, 1] = ![1, 1, 1] := by decide +kernel

/-- **c(0) is the neutral**: Ct = Cp = 0 comes back as a neutral in PixlRGB for any
    componentwise transfer (the PQ EOTF) and scale (WHITE_NITS). -/
theorem back_neutral (pq : ℚ → ℚ) (I W : ℚ) :
    (Minv * rgbToXyz rec2020) *ᵥ ((1 / W) • (inv3 lms *ᵥ (fun j => pq ((inv3 ipt *ᵥ ![I, 0, 0]) j)))) =
      ![pq I / W, pq I / W, pq I / W] := by
  rw [ipt_inv_neutral]
  have h : (fun j => pq ((![I, I, I] : Fin 3 → ℚ) j)) = ![pq I, pq I, pq I] := by
    funext j; fin_cases j <;> rfl
  rw [h, lms_inv_neutral, mulVec_smul]
  have h1 : ![pq I, pq I, pq I] = pq I • (![1, 1, 1] : Fin 3 → ℚ) := by
    funext j; fin_cases j <;> simp
  rw [h1, mulVec_smul, from2020_white]
  funext j; fin_cases j <;> simp [div_eq_mul_inv, mul_comm]

/-- The exact LMS of XYZ (through Rec.2020's inverse). -/
def lmsXyz : M3 := !![(7024745604248661846983 : ℚ) / 4773464221525025500, (13639651557971570349233 : ℚ) / 4773464221525025500, (-701756359256553840517 : ℚ) / 4773464221525025500;
    (-7511171463494237683509 : ℚ) / 9546928443050051000, (43033285568730226002241 : ℚ) / 9546928443050051000, (2947475254037297503991 : ℚ) / 9546928443050051000;
    (276849441337250134029 : ℚ) / 9546928443050051000, (2926546690421033523279 : ℚ) / 9546928443050051000, (32977625837411336256529 : ℚ) / 9546928443050051000]

theorem lmsXyz_eq : lmsXyz = lmsInt * inv3 (rgbToXyz rec2020) := by decide +kernel

/-- **Every colour's LMS is positive** (each vertex of the guard's range, so the
    hull of all colours): PQ never clamps a colour's L′M′S′, so the path starts on
    the pixel, c(1) = v, by Curves.pqEotf_pqInv. -/
theorem lms_positive : ∀ p ∈ visibleRange, ∀ j, 0 < (lmsXyz *ᵥ xyz1 p) j := by decide +kernel

/-! ## boundary: the Illinois search keeps a point inside -/

structure St where
  lo : ℝ
  flo : ℝ
  hi : ℝ
  fhi : ℝ
  side : ℤ

/-- One pass of the loop, as written: the regula-falsi point when it falls strictly
    inside, else the midpoint; a value ≤ 0 moves \`lo\` (NaN fails \`≤ 0\` in the code,
    so it moves \`hi\`: outside). -/
noncomputable def pick (s : St) : ℝ :=
  let k₀ := (s.lo * s.fhi - s.hi * s.flo) / (s.fhi - s.flo)
  if s.lo < k₀ ∧ k₀ < s.hi then k₀ else (s.lo + s.hi) / 2

noncomputable def upd (f : ℝ → ℝ) (s : St) (k : ℝ) : St :=
  if f k ≤ 0 then ⟨k, f k, s.hi, if s.side < 0 then s.fhi / 2 else s.fhi, -1⟩
  else ⟨s.lo, if 0 < s.side then s.flo / 2 else s.flo, k, f k, 1⟩

noncomputable def step (f : ℝ → ℝ) (s : St) : St := upd f s (pick s)

noncomputable def run (f : ℝ → ℝ) (width : ℝ) : ℕ → St → St
  | 0, s => s
  | n + 1, s => if s.hi - s.lo ≤ width then s else run f width n (step f s)

def Inv (f : ℝ → ℝ) (reach : ℝ) (s : St) : Prop := f s.lo ≤ 0 ∧ 0 ≤ s.lo ∧ s.lo < s.hi ∧ s.hi ≤ reach

theorem pick_between {s : St} (h : s.lo < s.hi) : s.lo < pick s ∧ pick s < s.hi := by
  unfold pick; simp only
  split_ifs with hc
  · exact hc
  · constructor <;> linarith

theorem step_inv {f : ℝ → ℝ} {reach : ℝ} {s : St} (h : Inv f reach s) : Inv f reach (step f s) := by
  obtain ⟨h1, h2, h3, h4⟩ := h
  obtain ⟨hk1, hk2⟩ := pick_between h3
  unfold step upd
  by_cases hv : f (pick s) ≤ 0
  · rw [if_pos hv]; exact ⟨hv, by linarith, hk2, h4⟩
  · rw [if_neg hv]; exact ⟨h1, h2, hk1, by linarith⟩

/-- **What boundary returns is inside**: f(lo) ≤ 0, 0 ≤ lo < reach, whatever
    the number of passes, given the caller's f(0) ≤ 0 (hold: the neutral at the
    pixel's luminance, below T; reach: checked before the call). -/
theorem run_inv {f : ℝ → ℝ} {reach w : ℝ} : ∀ (n : ℕ) (s : St), Inv f reach s → Inv f reach (run f w n s)
  | 0, s, h => h
  | n + 1, s, h => by
    unfold run; split_ifs
    · exact h
    · exact run_inv n _ (step_inv h)

theorem boundary_inside {f : ℝ → ℝ} {reach w f1 : ℝ} (h0 : f 0 ≤ 0) (hr : 0 < reach) (n : ℕ) :
    f (run f w n ⟨0, f 0, reach, f1, 0⟩).lo ≤ 0 := (run_inv n _ ⟨h0, le_refl 0, hr, le_refl reach⟩).1

/-! ## hold's soft move toward white: r′ = κ + (1 − κ)(1 − e^(−(r − κ)/(1 − κ))) -/

/-- r′ lies in [κ, 1) and never above r: the colour lands at k = r′·c_b, which is at
    most c_b (inside, when the path's inside is an interval from the neutral, as
    the fuzz finds) and at most 1 (its chroma never grows). -/
theorem soft_bounds {κ r : ℝ} (hκ0 : 0 ≤ κ) (hκ1 : κ < 1) (hr : κ ≤ r) :
    let r' := κ + (1 - κ) * (1 - Real.exp (-(r - κ) / (1 - κ)))
    κ ≤ r' ∧ r' < 1 ∧ r' ≤ r := by
  intro r'
  have h1 : 0 < 1 - κ := by linarith
  have hx : 0 ≤ (r - κ) / (1 - κ) := div_nonneg (by linarith) h1.le
  have he0 : 0 < Real.exp (-(r - κ) / (1 - κ)) := Real.exp_pos _
  have he1 : Real.exp (-(r - κ) / (1 - κ)) ≤ 1 := by
    rw [Real.exp_le_one_iff]; rw [neg_div]; linarith
  have hlin : 1 - (r - κ) / (1 - κ) ≤ Real.exp (-(r - κ) / (1 - κ)) := by
    have := Real.add_one_le_exp (-(r - κ) / (1 - κ)); rw [neg_div] at this ⊢; linarith
  refine ⟨by nlinarith, by nlinarith, ?_⟩
  have : (1 - κ) * (1 - Real.exp (-(r - κ) / (1 - κ))) ≤ (1 - κ) * ((r - κ) / (1 - κ)) :=
    mul_le_mul_of_nonneg_left (by linarith) h1.le
  rw [mul_div_cancel₀ _ h1.ne'] at this
  show κ + (1 - κ) * (1 - Real.exp (-(r - κ) / (1 - κ))) ≤ r
  linarith

end PixlRGB.Ictcp
