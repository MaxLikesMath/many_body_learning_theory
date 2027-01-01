import MBL.Dynamics

/-! Forecasting accuracy. The temporal bound needs contraction only in the
direction in which the old error is propagated. The branch identities are
finite expectations and make no stationarity assumption. -/
noncomputable section
namespace MBL.Dynamics
open Finset

section Newton
variable {R : Type*} [Ring R] (K : R)

/-- Partial binomial expansion, including the indicated final order. -/
def partialSum (n : ℕ) : ℕ → R
  | 0 => 1
  | q+1 => partialSum n q + n.choose (q+1) • (K-1)^(q+1)

theorem partial_eq (n q : ℕ) :
    partialSum K n q = ∑ j ∈ range (q+1), n.choose j • (K-1)^j := by
  induction q with
  | zero => simp [partialSum]
  | succ q ih => rw [partialSum, ih, sum_range_succ _ (q+1)]

theorem partial_step (n q : ℕ) :
    K * partialSum K n q =
      partialSum K (n+1) q + n.choose q • (K-1)^(q+1) := by
  induction q with
  | zero => simp [partialSum]
  | succ q ih =>
    have rec' : partialSum K (n+1) (q+1) =
        partialSum K (n+1) q + (n+1).choose (q+1) • (K-1)^(q+1) := rfl
    rw [partialSum, mul_add, ih, rec', Nat.choose_succ_succ,
        add_nsmul, mul_smul_comm, pow_succ' _ (q+1)]
    have e : K * (K-1)^(q+1) = (K-1)^(q+1) + (K-1)*(K-1)^(q+1) := by
      rw [sub_mul, one_mul]
      abel
    rw [e, nsmul_add]
    abel

theorem partial_zero (q : ℕ) : partialSum K 0 q = 1 := by
  induction q with
  | zero => rfl
  | succ q ih => simp [partialSum, ih]

end Newton

/-- No norm bound on the whole difference operator is required. -/
theorem remainder {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    (K : E →L[ℝ] E) (x : E) (contract : ∀ y, ‖K y‖ ≤ ‖y‖) (q n : ℕ) :
    ‖(K^n) x - (partialSum K n q) x‖ ≤
      (n.choose (q+1) : ℝ) * ‖((K-1)^(q+1)) x‖ := by
  induction n with
  | zero => simp [partial_zero]
  | succ n ih =>
    have e : (K^(n+1)) x - (partialSum K (n+1) q) x =
        K ((K^n) x - (partialSum K n q) x) + n.choose q • (((K-1)^(q+1)) x) := by
      rw [map_sub, pow_succ']
      change (K * K^n) x - _ = (K * K^n) x - (K * partialSum K n q) x + _
      rw [partial_step, ContinuousLinearMap.add_apply, ContinuousLinearMap.smul_apply]
      abel
    rw [e, Nat.choose_succ_succ, Nat.cast_add, add_mul, add_comm (_ * _)]
    exact (norm_add_le _ _).trans (add_le_add ((contract _).trans ih) (norm_nsmul_le _ _))

section Finite
variable {I : Type} [Fintype I]

theorem paired (p y : I → ℝ) (hp : ∑ i, p i = 1) (a : ℝ) :
    ∑ i, ∑ j, p i * p j * ((y i-a)*(y j-a)) = ((∑ i, p i*y i)-a)^2 := by
  have e : ∑ i, p i * (y i - a) = (∑ i, p i * y i) - a := by
    simp_rw [mul_sub, sum_sub_distrib, ← sum_mul, hp, one_mul]
  rw [← e, sq, sum_mul]
  simp only [mul_sum]
  exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => by ring

/-- Collision bound for the probability assigned to any proposed category. -/
theorem collision [DecidableEq I] (p : I → ℝ) (hp : ∑ i, p i = 1) (j : I) :
    (1 - p j)^2 ≤ (Fintype.card I - 1 : ℝ) * ((∑ i, (p i)^2) - (p j)^2) := by
  let s := univ.erase j
  have e : ∑ i ∈ s, p i = 1-p j := by rw [sum_erase_eq_sub (mem_univ j), hp]
  have a : (s.card : ℝ) = (Fintype.card I - 1 : ℝ) := by
    simp [s, Nat.cast_sub (Fintype.card_pos_iff.mpr ⟨j⟩)]
  have b : (∑ i ∈ s, (p i)^2) = (∑ i, (p i)^2) - (p j)^2 :=
    sum_erase_eq_sub (mem_univ j)
  rw [← e, ← a, ← b]
  have h : 0 ≤ ∑ i ∈ s, ∑ k ∈ s, (p i - p k)^2 :=
    sum_nonneg fun i _ => sum_nonneg fun k _ => sq_nonneg _
  simp only [sub_sq, sum_add_distrib, sum_sub_distrib, sum_const, nsmul_eq_mul,
    ← mul_sum, ← sum_mul] at h
  nlinarith

/-- A learnable signal has a strictly positive response to its own field
when at least one active coordinate carries a nonzero component. -/
theorem positive_self (d u : I → ℝ) (hd : ∀ i, 0 ≤ d i) (j : I)
    (hj : 0 < d j) (hu : u j ≠ 0) : 0 < Optimizer.work d u u := by
  simp only [Optimizer.work, mul_assoc]
  apply sum_pos'
  · exact fun i _ => mul_nonneg (hd i) (mul_self_nonneg _)
  · exact ⟨j,mem_univ j,mul_pos hj (mul_self_pos.mpr hu)⟩

/-- Finite comparison with a fixed candidate reader. The last summand is
the gain due to refitting. The penalty of the old reader cancels. -/
theorem reader_gain (p y f change : I → ℝ) (penalty optimum : ℝ) :
    (∑ i, p i * (y i - f i)^2) + penalty - optimum =
      2 * (∑ i, p i * (y i - f i) * change i) - (∑ i, p i * (change i)^2) +
      ((∑ i, p i * (y i - (f i + change i))^2) + penalty - optimum) := by
  have h (i : I) : p i * (y i - f i)^2 =
      2 * (p i * (y i - f i) * change i) - p i * (change i)^2 +
      p i * (y i - (f i + change i))^2 := by ring
  simp_rw [h, sum_add_distrib, sum_sub_distrib, ← mul_sum]
  ring

end Finite
end MBL.Dynamics
