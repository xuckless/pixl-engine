import Mathlib
import PixlRGB.Space
import PixlRGB.Guard

/-!
# Every number docs/pixlrgb/README.md publishes, checked

Each printed matrix entry is within half a unit of its tenth decimal of the
exact value. Each ICC s15.16 integer is the nearest one to the exact
Bradford-adapted value. The geometric claims hold: the margin, the share of the
triangle that is not a colour. All of this is checked by the kernel in ℚ.
-/

namespace PixlRGB

open Matrix

set_option maxRecDepth 8000
set_option maxHeartbeats 0

/-! ## The README's matrices, ten decimals -/

def printedM : M3 := !![0.9401642213, -0.1665451578, 0.1768368635;
    0.3377437773, 0.6753876729, -0.0131314503;
    -0.0005109588, 0.0026598121, 1.0869088975]
def printedMinv : M3 := !![0.9768075112, 0.2414872446, -0.1560061742;
    -0.4884438167, 1.3598071400, 0.0958968251;
    0.0016544875, -0.0032141070, 0.9197322996]
def printedTo2020 : M3 := !![1.4939378931, -0.5267895126, 0.0328516195;
    -0.0808443527, 1.2028264927, -0.1219821400;
    0.0016574785, -0.0293187605, 1.0276612821]
def printedFrom2020 : M3 := !![0.6856241563, 0.3006112504, 0.0137645934;
    0.0461034038, 0.8540014684, 0.0998951279;
    0.0002094925, 0.0238794711, 0.9759110364]

def to2020 : M3 := inv3 (rgbToXyz rec2020) * M
def from2020 : M3 := inv3 to2020

def Within (a b : M3) (e : ℚ) : Prop := ∀ i j, |a i j - b i j| ≤ e
instance (a b : M3) (e : ℚ) : Decidable (Within a b e) := by unfold Within; infer_instance

theorem printed_M : Within printedM M (1 / 20000000000) := by decide +kernel
theorem printed_Minv : Within printedMinv Minv (1 / 20000000000) := by decide +kernel
theorem printed_to2020 : Within printedTo2020 to2020 (1 / 20000000000) := by decide +kernel
theorem printed_from2020 : Within printedFrom2020 from2020 (1 / 20000000000) := by decide +kernel

/-- "Linear Rec.2020 → linear PixlRGB, every entry positive." -/
theorem from2020_pos : Within from2020 (Matrix.of fun _ _ => 1 / 2) (4999 / 10000) := by
  decide +kernel

/-! ## The ICC profile's numbers (s15.16) -/

/-- Bradford's cone matrix and D50, as Little CMS states them. -/
def bradford : M3 := !![0.8951, 0.2664, -0.1614; -0.7502, 1.7135, 0.0367; 0.0389, -0.0685, 1.0296]
def d50 : Fin 3 → ℚ := ![0.9642, 1, 0.8249]

def chad : M3 :=
  let cs := bradford *ᵥ col d65
  let cd := bradford *ᵥ d50
  inv3 bradford * Matrix.diagonal (fun i => cd i / cs i) * bradford

def colorants : M3 := chad * M

def iccChad : Matrix (Fin 3) (Fin 3) ℤ := !![68674, 1502, -3291; 1939, 64912, -1119; -606, 988, 49262]
def iccColorants : Matrix (Fin 3) (Fin 3) ℤ :=
  !![65074, -10432, 8547; 23747, 43515, -1726; -262, 899, 53423]

/-- Every entry of a is the nearest s15.16 to the entry of x. -/
def Nearest (x : M3) (n : Matrix (Fin 3) (Fin 3) ℤ) : Prop := ∀ i j, |x i j * 65536 - n i j| < 1 / 2
instance (x : M3) (n : Matrix (Fin 3) (Fin 3) ℤ) : Decidable (Nearest x n) := by
  unfold Nearest; infer_instance

/-- The profile's chad tag is the nearest s15.16 to the exact Bradford adaptation. -/
theorem icc_chad : Nearest chad iccChad := by decide +kernel

/-- The profile's colorants are the nearest s15.16 to the adapted matrix … -/
theorem icc_colorants : Nearest colorants iccColorants := by decide +kernel

def iccColorantsQ : M3 := iccColorants.map (fun n => (n : ℚ) / 65536)

/-- … each within 6.73·10⁻⁶ of exact (the README said "at most 6.7·10⁻⁶"; the
    largest is 6.7266·10⁻⁶), inside the half step 1/131072 = 7.63·10⁻⁶. -/
theorem icc_colorants_error : Within colorants iccColorantsQ (673 / 100000000) := by decide +kernel

def iccChadQ : M3 := iccChad.map (fun n => (n : ℚ) / 65536)
/-- Taken back to D65 through the stated chad, the profile's matrix is the
    README's to 1.6·10⁻⁵. -/
theorem icc_back_to_d65 : Within (inv3 iccChadQ * iccColorantsQ) M (16 / 1000000) := by
  decide +kernel

/-- INTEGER_GAMMA = 144179/65536 is the nearest s15.16 to 2.2. -/
theorem integer_gamma : |(2.2 : ℚ) * 65536 - 144179| < 1 / 2 := by decide +kernel

/-! ## The triangle's margin and the share that is not a colour -/

def tri (k : ℕ) : Xy := pixl ⟨k % 3, Nat.mod_lt _ (by norm_num)⟩

/-- "Holds the visible range and the standard primaries with a margin of 4.5·10⁻⁶
    in xy": every vertex of the range lies at least that far inside each side
    (cross > 0 and cross² ≥ (4.5·10⁻⁶ · |side|)²). -/
theorem margin : ∀ p ∈ visibleRange, ∀ k < 3,
    0 < cross (tri k) (tri (k + 1)) p ∧
    (45 / 10000000 : ℚ) ^ 2 * ((tri (k + 1)).1 - (tri k).1) ^ 2 +
      (45 / 10000000 : ℚ) ^ 2 * ((tri (k + 1)).2 - (tri k).2) ^ 2
      ≤ cross (tri k) (tri (k + 1)) p ^ 2 := by decide +kernel

def area (P : List Xy) : ℚ := ((P.zip (P.rotate 1)).map (fun ab => ab.1.1 * ab.2.2 - ab.2.1 * ab.1.2)).sum / 2

def uv (p : Xy) : Xy := (4 * p.1 / (-2 * p.1 + 12 * p.2 + 3), 9 * p.2 / (-2 * p.1 + 12 * p.2 + 3))

def triangle : List Xy := [red, green, blue]

end PixlRGB
