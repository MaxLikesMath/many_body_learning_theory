import Mathlib.Data.ZMod.Basic
import Mathlib.Tactic.FinCases
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp
import Mathlib.Analysis.SpecialFunctions.ExpDeriv

/-! Walsh orbitals on a finite cube. Addition of masks is symmetric difference. -/
noncomputable section
namespace MBL

abbrev Cube (n : ℕ) := Fin n → ZMod 2
variable {n : ℕ}

def signBit (x y : ZMod 2) : ℝ := if x = 0 ∨ y = 0 then 1 else -1
def χ (a v : Cube n) : ℝ := ∏ i, signBit (a i) (v i)

theorem xor_self (a : Cube n) : a + a = 0 := by
  funext i
  change a i + a i = 0
  exact (by decide : ∀ x : ZMod 2, x+x=0) (a i)

@[simp] theorem chi_zero (v : Cube n) : χ 0 v = 1 := by simp [χ, signBit]

theorem chi_symm (a v : Cube n) : χ a v = χ v a := by
  simp only [χ, signBit, or_comm]

theorem chi_add (a b v : Cube n) : χ (a+b) v = χ a v * χ b v := by
  unfold χ
  rw [← Finset.prod_mul_distrib]
  apply Finset.prod_congr rfl
  intro i _
  have g : ∀ x y z : ZMod 2, signBit (x+y) z = signBit x z * signBit y z := by
    intro x y z
    fin_cases x <;> fin_cases y <;> fin_cases z <;> norm_num [signBit]; decide
  exact g (a i) (b i) (v i)

theorem chi_sign (a v : Cube n) : χ a v = 1 ∨ χ a v = -1 := by
  have h : χ a v * χ a v = 1 := by rw [← chi_add, xor_self, chi_zero]
  have h' : (χ a v - 1)*(χ a v + 1) = 0 := by linarith
  rcases mul_eq_zero.mp h' with h1|h1
  · left; linarith
  · right; linarith

theorem chi_cancel {a : Cube n} (ha : a ≠ 0) : ∑ v, χ a v = 0 := by
  obtain ⟨i,hi⟩ : ∃ i, a i ≠ 0 := by
    by_contra! h
    exact ha (funext h)
  let e : Cube n := fun j => if j = i then 1 else 0
  have he : χ e a = -1 := by
    unfold χ
    rw [Finset.prod_eq_single i]
    · simp [e, signBit, hi]
    · intro j _ hj
      simp [signBit, e, hj]
    · simp
  have h := Equiv.sum_comp (Equiv.addRight e) (χ a)
  change (∑ v, χ a (v+e)) = ∑ v, χ a v at h
  have hflip (v : Cube n) : χ a (v+e) = -χ a v := by
    rw [chi_symm, chi_add, he, chi_symm v, mul_neg_one]
  simp_rw [hflip, Finset.sum_neg_distrib] at h
  linarith

theorem chi_orth (a b : Cube n) :
    ∑ v, χ a v * χ b v = if a=b then (Fintype.card (Cube n) : ℝ) else 0 := by
  simp_rw [← chi_add]
  split
  · subst b; simp [xor_self]
  · rename_i h
    apply chi_cancel
    intro hab
    exact h (add_right_cancel (hab.trans (xor_self b).symm))

def coeff (f : Cube n → ℝ) (a : Cube n) : ℝ :=
  (∑ v, f v * χ a v) / Fintype.card (Cube n)
def synth (g : Cube n → ℝ) (v : Cube n) : ℝ := ∑ a, g a * χ a v

theorem reconstruct (f : Cube n → ℝ) (v : Cube n) : synth (coeff f) v = f v := by
  unfold synth coeff
  simp_rw [div_mul_eq_mul_div, Finset.sum_mul]
  rw [← Finset.sum_div, Finset.sum_comm]
  simp_rw [mul_assoc, ← Finset.mul_sum]
  have ho (w : Cube n) : (∑ a, χ a w * χ a v) =
      if w = v then (Fintype.card (Cube n) : ℝ) else 0 := by
    have h (a : Cube n) : χ a w * χ a v = χ w a * χ v a := by
      rw [chi_symm a w, chi_symm a v]
    simp_rw [h, chi_orth]
  simp_rw [ho, mul_ite, mul_zero]
  rw [Fintype.sum_ite_eq']
  exact mul_div_cancel_right₀ _ (by positivity)

end MBL
