import MBL.Tail
import MBL.Distance

/-! The interface between the table contractions, the clock, and projections. -/
noncomputable section
namespace MBL
open scoped RealInnerProductSpace
variable {n s d : ℕ} {w : Cube n → ℝ}

/-- State table row, as opposed to a state mode for just one input. -/
def tableT (S : Cube n → Cube s) (a : Cube s) := coeff (χ a ∘ S)

def combine {ι : Type} [Fintype ι] (R : ι → Cube n → ℝ) (p : ι → ℝ)
    (a : Cube n) := ∑ i, p i * R i a

theorem combine_coeff {ι : Type} [Fintype ι] (R : ι → Cube n → ℝ) (p : ι → ℝ) :
    coeff (fun v => ∑ i, p i * R i v) = combine (fun i => coeff (R i)) p := by
  funext a
  unfold coeff combine
  simp_rw [Finset.sum_mul]
  rw [Finset.sum_comm, Finset.sum_div]
  apply Finset.sum_congr rfl
  intro i _
  simp_rw [mul_assoc, ← Finset.mul_sum, mul_div_assoc]

theorem depth_kernel {L : ℕ} (U : Cube n → Cube d → ℝ)
    (c : Clock w (fun v k => output U k v) L)
    (hw : ∀ v, 0 ≤ w v) (hm : 0 < mass w) (p : Cube d → ℝ) :
    let q := fun y : Cube d → ℝ => ∑ k, p k * y k
    (∀ i < L, 0 ≤ c.increment q i) ∧
    (∑ i ∈ Finset.range L, c.increment q i) =
      contract w (combine (G U) p) (combine (G U) p) := by
  intro q
  obtain ⟨hi,hs⟩ := c.decomposition hw hm q
  refine ⟨hi,hs.trans ?_⟩
  change cov w (fun v => ∑ k, p k * output U k v) (fun v => ∑ k, p k * output U k v) = _
  rw [push_cov, combine_coeff (output U)]
  rfl

theorem signal_test (hw : ∀ v, 0 ≤ w v) (hm : mass w ≠ 0)
    (f g : Cube n → ℝ) :
    ⟪signal w f, embed w g⟫ / mass w = contract w (coeff f) (coeff g) := by
  rw [← push_cov, ← signal_cov hw hm]
  unfold signal
  rw [embed_inner hw, embed_inner hw]
  simp_rw [show ∀ v, w v * center w f v * center w g v =
    w v * center w f v * g v - w v * center w f v * avg w g from
      fun v => by simp only [center, mul_sub]]
  rw [Finset.sum_sub_distrib, ← Finset.sum_mul _ _ (avg w g), centered_sum hm, zero_mul, sub_zero]

/-- Solve the Gram normal equations on all table modes. Any solution
works, even for a singular covariance. h contains the readout coefficients. -/
theorem normal_equations (hw : ∀ v, 0 ≤ w v) (hm : mass w ≠ 0)
    (S : Cube n → Cube s) (f : Cube n → ℝ) (h : Cube s → ℝ)
    (normal : ∀ a, contract w (coeff f) (tableT S a) =
      contract w (combine (tableT S) h) (tableT S a)) :
    energy w (observable w S) f = contract w (coeff f) (combine (tableT S) h) := by
  let g := synth h ∘ S
  have hg : coeff g = combine (tableT S) h :=
    combine_coeff (fun i => χ i ∘ S) h
  have mem : signal w g ∈ observable w S :=
    obs_mem w S (fun s => synth h s - avg w g)
  have orth : ∀ y ∈ observable w S, ⟪signal w f - signal w g,y⟫ = 0 := by
    rw [← modes_complete]
    intro y hy
    induction hy using Submodule.span_induction with
    | mem x hx =>
      obtain ⟨a,_,rfl⟩ := hx
      rw [inner_sub_left, sub_eq_zero]
      apply (div_left_inj' hm).mp
      rw [signal_test hw hm, signal_test hw hm, hg]
      exact normal a
    | zero => simp
    | add x y _ _ hx hy => rw [inner_add_right,hx,hy,add_zero]
    | smul t x _ hx => rw [real_inner_smul_right,hx,mul_zero]
  have hp := eq_orthogonalProjection_of_mem_of_inner_eq_zero mem orth
  have he := orth _ mem
  rw [inner_sub_left, sub_eq_zero, real_inner_self_eq_norm_sq] at he
  unfold energy
  rw [← Submodule.norm_coe, hp, ← he, signal_cov hw hm, push_cov, hg]

/-- t controls the background Hamiltonian. x is the independent source. -/
theorem mixed_distance {E : Finset (Cube n)} {k : ℕ}
    (J : Cube n → ℝ) (S : Cube n → Cube d → Cube s) (γ : Cube s)
    (i j : Cube d) (U : Cube n → Cube d → ℝ)
    (h : Separated (Reach E k) (T S γ i) (G U j)) :
    iteratedDeriv k (fun t =>
      deriv (fun x => avg (tilt (gibbs E J t) (output U j) x) (stateMode S γ i)) 0) 0 = 0 := by
  simp_rw [fun t => (susceptibility _ (mass_pos E J t).ne' S γ i j U).deriv]
  exact response_distance J h
end MBL
