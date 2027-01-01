import MBL.Dynamics
import MBL.FiniteOrder

/-! A weighted budget for paths that ever leave a filtration. The projection
is applied after every step. Returning paths are included in the error. -/
noncomputable section
namespace MBL.Dynamics
open Finset

section Selection
variable {D : Type} [Fintype D] [DecidableEq D] {A I : D → Type}
  [∀ d, Fintype (A d)] [∀ d, DecidableEq (I d)]

theorem tensor_order (L : ∀ d, Orbital (A d) (I d)) (a b c : ∀ d, I d)
    (h : (Orbital.product L).tensor a b c ≠ 0) :
    Orbital.interactionOrder L c ≤ Orbital.interactionOrder L a +
      Orbital.interactionOrder L b := by
  rw [Orbital.tensor_product] at h
  unfold Orbital.interactionOrder
  refine le_trans (card_le_card ?_) (card_union_le _ _)
  intro d hd
  have hc := (mem_filter.mp hd).2
  simp only [mem_union, mem_filter, mem_univ, true_and]
  by_contra! e
  apply h
  apply prod_eq_zero (mem_univ d)
  rw [e.1, e.2]
  simpa [Orbital.tensor, (L d).constant, Ne.symm hc] using
    (L d).orth (L d).unit (c d)

end Selection

section Escape
variable {I : Type*} [Fintype I]

def weight (w x : I → ℝ) := ∑ i, w i * |x i|

def move (T : I → I → ℝ) (x : I → ℝ) (i : I) := ∑ j, T i j * x j

def retain (d : I → ℕ) (r : ℕ) (x : I → ℝ) (i : I) :=
  if d i ≤ r then x i else 0

def budget (T : I → I → ℝ) (w : I → ℝ) (M : ℝ) :=
  ∀ j, ∑ i, w i * |T i j| ≤ M * w j

variable (T : I → I → ℝ) (d : I → ℕ) (r : ℕ) (w : I → ℝ) (M L : ℝ)

theorem budget_bound (hw : ∀ i, 0 ≤ w i) (h : budget T w M) (x : I → ℝ) :
    weight w (move T x) ≤ M * weight w x := by
  unfold weight move
  calc
    _ ≤ ∑ i, ∑ j, w i * |T i j| * |x j| := by
      apply sum_le_sum
      intro i _
      refine (mul_le_mul_of_nonneg_left (abs_sum_le_sum_abs _ _) (hw i)).trans_eq ?_
      simp only [mul_sum, abs_mul, mul_assoc]
    _ ≤ _ := by
      rw [sum_comm, mul_sum]
      apply sum_le_sum
      intro j _
      rw [← sum_mul, ← mul_assoc]
      exact mul_le_mul_of_nonneg_right (h j) (abs_nonneg _)

/-- A unit discarded outside the cut consumes at least L units of budget. -/
theorem charge (hL : 0 ≤ L) (high : ∀ i, r < d i → L ≤ w i) (x y : I → ℝ) :
    L * weight 1 (x-retain d r y) + weight w (retain d r y) ≤
    L * weight 1 (x-y) + weight w y := by
  simp only [weight, Pi.sub_apply, Pi.one_apply, one_mul, mul_sum, ← sum_add_distrib]
  apply sum_le_sum
  intro i _
  by_cases hi : d i ≤ r
  · simp [retain, hi]
  simp only [retain, if_neg hi, sub_zero, abs_zero, mul_zero, add_zero]
  have e := mul_le_mul_of_nonneg_left (abs_add_le (x i - y i) (y i)) hL
  rw [sub_add_cancel, mul_add] at e
  exact e.trans (add_le_add_left (mul_le_mul_of_nonneg_right
    (high i (lt_of_not_ge hi)) (abs_nonneg _)) _)

/-- A sufficient condition for controlled repeated compression, with no
stationarity, detailed balance or normality hypothesis. -/
theorem escape (hM : 0 ≤ M) (hL : 0 ≤ L) (hw : ∀ i, 0 ≤ w i)
    (high : ∀ i, r < d i → L ≤ w i) (plain : budget T 1 M) (tilted : budget T w M)
    (x : I → ℝ) (n : ℕ) :
    L * weight 1 ((move T)^[n] x - (retain d r ∘ move T)^[n] x) +
      weight w ((retain d r ∘ move T)^[n] x) ≤ M^n * weight w x := by
  induction n with
  | zero => simp [weight]
  | succ n ih =>
    rw [Function.iterate_succ_apply', Function.iterate_succ_apply', Function.comp_apply]
    let a := (move T)^[n] x
    let b := (retain d r ∘ move T)^[n] x
    refine (charge d r w L hL high (move T a) (move T b)).trans ?_
    have e : move T a - move T b = move T (a-b) := by
      ext i
      simp [move, mul_sub, sum_sub_distrib]
    rw [e]
    refine (add_le_add (mul_le_mul_of_nonneg_left
      (budget_bound T 1 M (fun _ => zero_le_one) plain (a-b)) hL)
      (budget_bound T w M hw tilted b)).trans ?_
    rw [mul_left_comm L, ← mul_add, pow_succ', mul_assoc]
    exact mul_le_mul_of_nonneg_left ih hM

end Escape
end MBL.Dynamics
