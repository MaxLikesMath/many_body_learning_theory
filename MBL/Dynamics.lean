import MBL.Optimizer
import Mathlib.Data.Nat.Choose.Sum
import Mathlib.Tactic.NoncommRing

/-! Training pullbacks, finite response of couplings and projection errors.
The algebra of operators is generally noncommutative. Actions are on the left.
The reference law used in an orbital expansion need not be invariant. -/
noncomputable section
namespace MBL.Dynamics
open Finset

section Training
variable {Z B I : Type} [Fintype B]

/-- The draw probabilities may depend on the whole current program. -/
def kernel (p : Z → B → ℝ) (U : B → Z → Z) : Module.End ℝ (Z → ℝ) where
  toFun f z := ∑ b, p z b * f (U b z)
  map_add' f g := by ext; simp [mul_add, sum_add_distrib]
  map_smul' c f := by ext; simp [mul_sum, mul_left_comm]

def future (p : Z → B → ℝ) (U : B → Z → Z) (f : Z → ℝ) : ℕ → Z → ℝ
  | 0 => f
  | n+1 => fun z => ∑ b, p z b * future p U f n (U b z)

theorem future_eq (p : Z → B → ℝ) (U : B → Z → Z) (f : Z → ℝ) (n : ℕ) :
    future p U f n = (kernel p U ^ n) f := by
  induction n with
  | zero => simp [future]
  | succ n ih => rw [future, ih, pow_succ']; rfl

/-- Coefficient transport in the program basis. -/
theorem transport [Fintype Z] [Fintype I] [DecidableEq I] (A : Orbital Z I)
    (p : Z → B → ℝ) (U : B → Z → Z) (f : Z → ℝ) (i : I) :
    A.coef (kernel p U f) i =
      ∑ j, A.coef f j * A.coef (kernel p U (A.φ j)) i := by
  conv_lhs => rw [← A.reconstruct f]
  change (∑ z, A.μ z * A.φ i z * ∑ b, p z b * A.expand (A.coef f) (U b z)) =
    ∑ j, A.coef f j * ∑ z, A.μ z * A.φ i z * ∑ b, p z b * A.φ j (U b z)
  simp only [Orbital.expand, mul_sum]
  rw [sum_comm (f := fun j z => ∑ b, A.coef f j * (A.μ z * A.φ i z *
    (p z b * A.φ j (U b z))))]
  apply sum_congr rfl
  intro z _
  rw [sum_comm]
  exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => by ring

/-- Conditional prediction risk on any finite future tree (B may index paths). -/
theorem risk (p y : B → ℝ) (h : ∑ b, p b = 1) (a : ℝ) :
    ∑ b, p b * (y b - a)^2 =
    (∑ b, p b * (y b - ∑ j, p j * y j)^2) + ((∑ j, p j * y j) - a)^2 := by
  let m := ∑ j, p j * y j
  have e (b : B) : p b * (y b - a)^2 = p b * (y b - m)^2 +
      (p b * y b * (2*(m-a)) - p b * (m^2-a^2)) := by ring
  simp_rw [e, sum_add_distrib, sum_sub_distrib, ← sum_mul, h]
  dsimp [m]
  ring

/-- Finite change including the adaptive scale and simultaneous field movement. -/
theorem coupling [Fintype I] (d e u v a b : I → ℝ) :
    Optimizer.work e a b - Optimizer.work d u v =
      Optimizer.work (e-d) a b + Optimizer.work d (a-u) v +
      Optimizer.work d u (b-v) + Optimizer.work d (a-u) (b-v) := by
  simp only [Optimizer.work, ← sum_sub_distrib, ← sum_add_distrib]
  exact sum_congr rfl fun _ _ => by simp only [Pi.sub_apply]; ring

end Training

section Operator
variable {R : Type*} [Ring R] (K P : R)

/-- Newton expansion in an arbitrary operator ring. -/
theorem newton (n : ℕ) :
    K^n = ∑ j ∈ range (n+1), (K-1)^j * ↑(n.choose j) := by
  simpa using (Commute.one_right (K-1)).add_pow n

/-- Solve the inhomogeneous operator recurrence with the input on the right. -/
theorem forced (X D C : R) (h : X*K = D*X+C) (n : ℕ) :
    X*K^n = D^n*X + ∑ j ∈ range n, D^j*C*K^(n-1-j) := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [pow_succ K, ← mul_assoc, ih, add_mul, mul_assoc, h, mul_add, ← mul_assoc,
        ← pow_succ, sum_mul, sum_range_succ]
    simp only [Nat.add_sub_cancel, Nat.sub_self, pow_zero, mul_one]
    rw [add_assoc, add_comm (D ^ n * C)]
    congr 2
    apply sum_congr rfl
    intro j hj
    have hj' := mem_range.mp hj
    rw [mul_assoc, ← pow_succ, show n - 1 - j + 1 = n - j by omega]

/-- Q K^n. The first term propagates an arbitrary unresolved initial observable. -/
theorem unresolved (hp : P*P=P) (n : ℕ) :
    (1-P)*K^n = ((1-P)*K*(1-P))^n*(1-P) +
      ∑ j ∈ range n, ((1-P)*K*(1-P))^j*((1-P)*K*P)*K^(n-1-j) := by
  apply forced
  rw [mul_assoc _ (1-P), show (1-P)*(1-P) = 1-P by
    rw [sub_mul, one_mul, mul_sub, mul_one, hp, sub_self, sub_zero]]
  noncomm_ring

/-- Discrete projected evolution before evaluating on any initial observable. -/
theorem memory (hp : P*P=P) (n : ℕ) :
    P*K^(n+1) = P*K*P*(P*K^n) +
      P*K*(1-P)*(((1-P)*K*(1-P))^n*(1-P) +
        ∑ j ∈ range n, ((1-P)*K*(1-P))^j*((1-P)*K*P)*K^(n-1-j)) := by
  have hq : (1-P)*(1-P) = 1-P := by
    rw [sub_mul, one_mul, mul_sub, mul_one, hp, sub_self, sub_zero]
  rw [← unresolved K P hp, ← mul_assoc _ P (K^n), ← mul_assoc _ (1-P) (K^n),
      mul_assoc (P*K) P P, hp, mul_assoc (P*K) (1-P) (1-P), hq, pow_succ']
  noncomm_ring

/-- A noncommutative telescoping identity, also valid at horizon zero. -/
theorem defect (hp : P*P=P) (n : ℕ) :
    K^n*P - (P*K*P)^n*P =
      ∑ j ∈ range n, K^j*((1-P)*K*P)*(P*K*P)^(n-1-j) := by
  have h : P*(P*K*P) = K*P + (-((1-P)*K*P)) := by
    rw [← mul_assoc, ← mul_assoc, hp]
    noncomm_ring
  have m : ∀ r : ℕ, P*(P*K*P)^r = (P*K*P)^r*P := by
    intro r
    apply Commute.pow_right
    show P*(P*K*P) = P*K*P*P
    rw [← mul_assoc, ← mul_assoc, hp, mul_assoc (P*K) P P, hp]
  have e := forced (P*K*P) _ _ _ h n
  simp only [m, mul_neg, neg_mul, sum_neg_distrib] at e
  rw [e]
  abel

theorem invariant (hp : P*P=P) (closed : (1-P)*K*P=0) (n : ℕ) :
    K^n*P = (P*K*P)^n*P := by
  apply sub_eq_zero.mp
  simp [defect K P hp n, closed]

end Operator

section Bound
variable {R : Type*} [NormedRing R] (K P : R)

theorem closure_bound (hp : P*P=P) (n : ℕ) :
    ‖K^n*P - (P*K*P)^n*P‖ ≤
      ∑ j ∈ range n, ‖K^j‖ * ‖(1-P)*K*P‖ * ‖(P*K*P)^(n-1-j)‖ := by
  rw [defect K P hp]
  refine (norm_sum_le _ _).trans (sum_le_sum fun j _ => ?_)
  exact (norm_mul_le _ _).trans
    (mul_le_mul_of_nonneg_right (norm_mul_le _ _) (norm_nonneg _))

theorem stable_bound (hp : P*P=P) (n : ℕ) {a b : ℝ}
    (ha : ∀ j < n, ‖K^j‖ ≤ a) (hb : ∀ j < n, ‖(P*K*P)^j‖ ≤ b) :
    ‖K^n*P - (P*K*P)^n*P‖ ≤ n * (a * ‖(1-P)*K*P‖ * b) := by
  refine (closure_bound K P hp n).trans ?_
  rw [← nsmul_eq_mul, ← card_range n, ← sum_const]
  simp only [card_range]
  apply sum_le_sum
  intro j hj
  have hj' := mem_range.mp hj
  exact mul_le_mul (mul_le_mul_of_nonneg_right (ha j hj') (norm_nonneg _))
    (hb _ (by omega)) (norm_nonneg _) (mul_nonneg ((norm_nonneg _).trans (ha j hj'))
      (norm_nonneg _))

end Bound
end MBL.Dynamics
