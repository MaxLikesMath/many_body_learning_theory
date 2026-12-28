import MBL.Scale.Coarse
import MBL.Scale.Energy
import MBL.Scale.Symmetry
import MBL.Scale.Rank

/-! Applying the general identities to actual rule and density changes. -/
noncomputable section
namespace MBL.Scale
open scoped Matrix RealInnerProductSpace
variable {V X I K H : Type} [Fintype X] [Fintype V] [Fintype K] [Fintype I]
  [DecidableEq K] [DecidableEq I]

/-- A column of the field is exactly the score of the corresponding rule
perturbation against the program's actual logit, including incomplete support. -/
theorem score_column (D : Orbital X K) (B : Orbital V I) (P : X → ℝ)
    (g : V → X → ℝ) (v : V) (j : K) :
    B.expand (((B.G D g)ᵀ * gram D P)ᵀ j) v = ∑ x, P x * D.φ j x * g v x := by
  have e (k : K) : B.expand (B.G D g k) v = D.coef (g v) k :=
    congrFun (B.reconstruct (D.readout g k)) v
  have h := source D P (D.coef (g v)) j
  rw [D.reconstruct] at h
  rw [← h]
  unfold Orbital.expand
  simp only [Matrix.transpose_apply, Matrix.mul_apply, Finset.sum_mul, Matrix.mulVec,
    Matrix.dotProduct]
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro k _
  rw [← e k, Orbital.expand, Finset.mul_sum]
  have sym : gram D P k j = gram D P j k :=
    Finset.sum_congr rfl fun _ _ => by ring
  rw [sym]
  exact Finset.sum_congr rfl fun _ _ => by ring

theorem rule_response (D : Orbital X K) (B : Orbital V I) (P : X → ℝ)
    (g : V → X → ℝ) (T : Matrix H I ℝ) (w : V → ℝ) (hw : mass w ≠ 0)
    (t : ℝ) (i : H) (j : K) :
    HasDerivAt (fun u => avg (tilt w (fun v => ∑ x, P x * D.φ j x * g v x)
      (u*t)) (B.expand (T i)))
      (t * ((T * B.covariance w * (B.G D g)ᵀ * gram D P) i j)) 0 := by
  rw [← funext (fun v => score_column D B P g v j)]
  exact response D B _ _ _ _ hw _ _ _

/-- Averaging over a nonempty family of measure-preserving symmetries
preserves every invariant program's score. -/
theorem average_invariant [Fintype H] [Nonempty H] (e : H → Equiv.Perm X)
    (P f g : X → ℝ) (hp : ∀ h x, P (e h x) = P x) (hg : ∀ h x, g (e h x) = g x) :
    ∑ x, P x * ((∑ h, f (e h x)) / Fintype.card H) * g x =
      ∑ x, P x * f x * g x := by
  have a (h : H) : ∑ x, P x * f (e h x) * g x = ∑ x, P x * f x * g x := by
    simpa only [hg, mul_assoc] using reindex (e h) (hp h) (fun x => f x * g x)
  simp only [← mul_div_assoc, div_mul_eq_mul_div, ← Finset.sum_div,
    Finset.mul_sum, Finset.sum_mul]
  rw [Finset.sum_comm]
  simp only [a, Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
  exact mul_div_cancel_left₀ _ (by positivity)

/-- Product atoms can have distinct alphabets. A nonconstant mode outside
the singleton shell necessarily has order at least two. -/
theorem higher_order {D : Type} [Fintype D] [DecidableEq D] {A L : D → Type}
    [∀ d, Fintype (A d)] [∀ d, DecidableEq (L d)] (R : ∀ d, Orbital (A d) (L d))
    (i : ∀ d, L d) (hi : i ≠ (Orbital.product R).unit)
    (h : Orbital.interactionOrder R i ≠ 1) : 2 ≤ Orbital.interactionOrder R i := by
  have hp : 0 < Orbital.interactionOrder R i := by
    apply Finset.card_pos.mpr
    by_contra hn
    apply hi
    funext d
    by_contra he
    exact hn ⟨d, Finset.mem_filter.mpr ⟨Finset.mem_univ d, he⟩⟩
  omega

/-- The floor of a positive diameter at least one gives its exact dyadic shell. -/
theorem dyadic (r : ℝ) (hr : 1 ≤ r) :
    let j := Nat.log 2 ⌊r⌋₊
    (2:ℝ)^j ≤ r ∧ r < (2:ℝ)^(j+1) := by
  intro j
  have h : 0 < ⌊r⌋₊ := Nat.floor_pos.mpr hr
  constructor
  · refine le_trans ?_ (Nat.floor_le (by linarith : 0 ≤ r))
    exact_mod_cast Nat.pow_log_le_self 2 h.ne'
  · refine lt_of_lt_of_le (Nat.lt_floor_add_one r) ?_
    exact_mod_cast Nat.lt_pow_succ_log_self (by decide : 1 < 2) ⌊r⌋₊

/-- Combining the density tail with the loss estimate gives a guarantee
even when the truncated density takes negative values. -/
theorem truncation_cost [Nonempty V] (D : Orbital X K) (P : X → ℝ)
    (keep : Finset K) (idx : K → ℕ) {A p : ℝ} (hp : 1/2 < p)
    {q n : ℕ} (hq : 0 < q) (hn : q ≤ n)
    (hi : Set.InjOn idx ↑(Finset.univ \ keep : Finset K))
    (hr : ∀ i ∈ Finset.univ \ keep, idx i ∈ Finset.Ico q n)
    (hb : ∀ i ∈ Finset.univ \ keep, |moment D P i| ≤ A * ((↑(idx i+1) : ℝ) ^ (-p)))
    (loss : V → X → ℝ) {w : V → ℝ} (hw : ∀ v, 0 < w v) (t B : ℝ)
    (hB : ∀ v, ‖embed D.μ (loss v)‖ ≤ B) :
    symKL (prob (tilt w (fun v => risk D.μ (density D P) (loss v) -
      risk D.μ (truncate D P keep) (loss v)) t)) (prob w) ≤
      t^2 * (B^2 * (A^2 * ((q:ℝ) ^ (1-2*p) / (2*p-1)))) :=
  (risk_change _ _ _ (fun x => (D.pos x).le) loss hw t B hB).trans
    (mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left
      (ranked_tail D P keep idx hp hq hn hi hr hb) (sq_nonneg _)) (sq_nonneg _))

end MBL.Scale
