import MBL.Clocked

/-! Response of an observable of a complete table to a source at a later
cut. The weights include the baseline likelihood. The measuring function,
including any suffix average used to construct it, stays fixed. -/
noncomputable section
namespace MBL.Cut
open scoped RealInnerProductSpace
variable {Ω Y : Type} [Fintype Ω] {w : Ω → ℝ} {F : Ω → Y} (c : Cut w F)

theorem predict_avg (q : Y → ℝ) :
    avg w (c.predict q ∘ c.table) = avg w (q ∘ F) := by
  have h := c.residual q (fun _ => 1)
  simp only [mul_one, mul_sub, Finset.sum_sub_distrib, sub_eq_zero] at h
  exact congrArg (fun x => x / mass w) h.symm

/-- Integrating the remaining layers preserves the covariance with every
probe of the table, even if that probe mixes different training examples. -/
theorem predict_cov (q : Y → ℝ) (g : c.S → ℝ) :
    cov w (g ∘ c.table) (q ∘ F) = cov w (g ∘ c.table) (c.predict q ∘ c.table) := by
  have h := c.residual q (g ∘ c.state)
  simp only [mul_sub, sub_mul, Finset.sum_sub_distrib, sub_eq_zero, mul_assoc] at h
  rw [cov_swap, cov_swap w (g ∘ c.table), cov, cov, c.predict_avg]
  exact congrArg (fun x => x / mass w - avg w (q ∘ F) * avg w (g ∘ c.table)) h

theorem predict_energy (hw : ∀ v, 0 ≤ w v) (hm : mass w ≠ 0) (q : Y → ℝ) :
    c.K q = cov w (c.predict q ∘ c.table) (c.predict q ∘ c.table) := by
  have mem : signal w (c.predict q ∘ c.table) ∈ observable w c.table :=
    obs_mem w c.table (fun s => c.predict q s - avg w (c.predict q ∘ c.table))
  have hp : (orthogonalProjection (observable w c.table) (signal w (q ∘ F)) : Vec Ω)
      = signal w (c.predict q ∘ c.table) := by
    apply projection_test mem
    intro g
    unfold signal
    rw [inner_sub_left, embed_inner hw, embed_inner hw, ← Finset.sum_sub_distrib]
    refine Eq.trans ?_ (c.residual q (g ∘ c.state))
    apply Finset.sum_congr rfl
    intro v _
    simp only [center, c.predict_avg, Function.comp_apply, table]
    ring
  unfold K energy
  rw [← Submodule.norm_coe, hp, ← signal_cov hw hm, real_inner_self_eq_norm_sq]

/-- The conditional prediction at the baseline attains the cut response. -/
theorem predict_response (hw : ∀ v, 0 ≤ w v) (hm : mass w ≠ 0) (q : Y → ℝ) :
    HasDerivAt (fun h => avg (tilt w (q ∘ F) h) (c.predict q ∘ c.table)) (c.K q) 0 := by
  rw [c.predict_energy hw hm, ← c.predict_cov]
  exact tilt_deriv _ _ _ hm

/-- No probe can have a larger squared slope per unit baseline variance. -/
theorem response_bound (hw : ∀ v, 0 ≤ w v) (hm : mass w ≠ 0)
    (q : Y → ℝ) (g : c.S → ℝ) :
    (deriv (fun h => avg (tilt w (q ∘ F) h) (g ∘ c.table)) 0)^2 ≤
      cov w (g ∘ c.table) (g ∘ c.table) * c.K q := by
  rw [(tilt_deriv _ _ _ hm).deriv, c.predict_cov, c.predict_energy hw hm,
    ← signal_cov hw hm, ← signal_cov hw hm, ← signal_cov hw hm,
    sq, div_mul_div_comm, div_mul_div_comm]
  exact div_le_div_of_nonneg_right (real_inner_mul_inner_self_le _ _) (mul_self_nonneg _)

end MBL.Cut
