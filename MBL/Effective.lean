import MBL.Clocked
import Mathlib.Analysis.SpecialFunctions.Log.Basic

/-! Finite suffix evidence and elimination of a layer.
The layer weights are probability masses if normalized.
The identities also hold with unnormalized quadrature weights. -/
noncomputable section
namespace MBL
variable {A B S X Ω Y : Type} [Fintype A] [Fintype B]

def evidence (p : A → ℝ) (β : ℝ) (L : A → ℝ) :=
  ∑ a, p a * Real.exp (-β * L a)
def free (p : A → ℝ) (β : ℝ) (L : A → ℝ) := -Real.log (evidence p β L) / β

theorem evidence_pos [Nonempty A] {p : A → ℝ} (hp : ∀ a, 0 < p a)
    (β : ℝ) (L : A → ℝ) : 0 < evidence p β L :=
  Finset.sum_pos (fun a _ => mul_pos (hp a) (Real.exp_pos _)) Finset.univ_nonempty

theorem exp_free {β : ℝ} (hβ : β ≠ 0) {p : A → ℝ} {L : A → ℝ}
    (hz : 0 < evidence p β L) :
    Real.exp (-β * free p β L) = evidence p β L := by
  unfold free
  rw [neg_mul, mul_div_cancel₀ _ hβ, neg_neg, Real.exp_log hz]

theorem eliminate [Nonempty B] (p : A → ℝ) (q : B → ℝ) (hq : ∀ b, 0 < q b)
    {β : ℝ} (hβ : 0 < β) (step : X → A → S) (L : S → B → ℝ) (x : X) :
    free (fun z : A × B => p z.1 * q z.2) β (fun z => L (step x z.1) z.2) =
    free p β (fun a => free q β (L (step x a))) := by
  unfold free
  congr 3
  unfold evidence
  rw [Fintype.sum_prod_type]
  apply Finset.sum_congr rfl
  intro a _
  change (∑ b, p a * q b * Real.exp (-β * L (step x a) b)) =
    p a * Real.exp (-β * free q β (L (step x a)))
  rw [exp_free hβ.ne' (evidence_pos hq _ _)]
  simp only [evidence, Finset.mul_sum, mul_assoc]

namespace Cut
variable [Fintype Ω] {w : Ω → ℝ} {F : Ω → Y} (c : Cut w F)

def suffixZ (s : c.S) := @mass c.B c.fb (c.tail s)

/-- Weighted marginalization for any test function of the full table. -/
theorem marginal (g : c.S → ℝ) :
    (∑ v, w v * g (c.table v)) =
    @Finset.sum c.A ℝ _ (@Finset.univ c.A c.fa)
      (fun a => c.prior a * c.suffixZ (c.state a) * g (c.state a)) := by
  letI := c.fa
  letI := c.fb
  rw [← Equiv.sum_comp c.join, Fintype.sum_prod_type]
  apply Finset.sum_congr rfl
  intro a _
  simp only [table, past, Equiv.symm_apply_apply, c.weight, suffixZ, mass,
    ← Finset.sum_mul, ← Finset.mul_sum]

theorem table_mass [DecidableEq c.S] (s : c.S) :
    (∑ v, if c.table v = s then w v else 0) =
    (@Finset.sum c.A ℝ _ (@Finset.univ c.A c.fa)
      (fun a => if c.state a = s then c.prior a else 0)) * c.suffixZ s := by
  letI := c.fa
  have h := c.marginal (fun t => if t = s then 1 else 0)
  simp only [mul_ite, mul_one, mul_zero] at h
  rw [h, Finset.sum_mul]
  apply Finset.sum_congr rfl
  intro a _
  split
  · rename_i hsa
    rw [hsa]
  · simp
end Cut
end MBL
