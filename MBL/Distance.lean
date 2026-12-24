import MBL.Selection
import MBL.Jets

/-! Vanishing derivatives below Walsh interaction distance. -/
noncomputable section
namespace MBL
open scoped ContDiff
variable {n : ℕ} {E : Finset (Cube n)} {a b : Cube n} {k : ℕ}

theorem raw_smooth (E : Finset (Cube n)) (J : Cube n → ℝ) (a : Cube n) :
    Smooth (raw E J a) := by
  unfold raw gibbs
  apply ContDiff.sum
  intro v _
  exact (contDiff_id.mul contDiff_const).exp.mul contDiff_const

theorem moment_smooth (E : Finset (Cube n)) (J : Cube n → ℝ) (a : Cube n) :
    Smooth (moment E J a) := by
  have h : Smooth (fun t => mass (gibbs E J t)) := by
    unfold mass gibbs
    exact ContDiff.sum (fun _ _ => (contDiff_id.mul contDiff_const).exp)
  exact (raw_smooth E J a).div h (fun t => (mass_pos E J t).ne')

theorem raw_deriv (E : Finset (Cube n)) (J : Cube n → ℝ) (a : Cube n) :
    deriv (raw E J a) = fun t => ∑ e ∈ E, (-J e) * raw E J (a+e) t := by
  funext t
  have h : HasDerivAt (raw E J a)
      (∑ v, gibbs E J t v * (-H E J v) * χ a v) t := by
    unfold raw
    apply HasDerivAt.sum
    intro v _
    simpa [gibbs] using (((hasDerivAt_id' t).mul_const (-H E J v)).exp.mul_const (χ a v))
  rw [h.deriv]
  unfold raw
  simp_rw [Finset.mul_sum]
  rw [Finset.sum_comm (s := E)]
  apply Finset.sum_congr rfl
  intro v _
  unfold H
  rw [← Finset.sum_neg_distrib, Finset.mul_sum, Finset.sum_mul]
  apply Finset.sum_congr rfl
  intro e _
  rw [chi_add]
  ring

theorem raw_distance (J : Cube n → ℝ) (h : ¬ Reach E k a) :
    iteratedDeriv k (raw E J a) 0 = 0 := by
  induction k generalizing a with
  | zero =>
    rw [iteratedDeriv_zero, raw_zero]
    apply chi_cancel
    rintro rfl
    exact h (reach_zero E 0)
  | succ k ih =>
    rw [iteratedDeriv_succ', raw_deriv]
    apply jet_sum (u := fun e t => (-J e) * raw E J (a+e) t)
    · exact fun e _ => contDiff_const.mul (raw_smooth E J _)
    · exact fun e he => jet_const _ (raw_smooth E J _) (ih (fun p => h (p.shift he)))

theorem moment_distance (J : Cube n → ℝ) (h : ¬ Reach E k a) :
    iteratedDeriv k (moment E J a) 0 = 0 := by
  have hs : Smooth (fun t => mass (gibbs E J t)) := by
    unfold mass gibbs
    exact ContDiff.sum (fun _ _ => (contDiff_id.mul contDiff_const).exp)
  unfold moment
  simp_rw [div_eq_mul_inv]
  apply jet_mul (raw_smooth E J _) (hs.inv (fun t => (mass_pos E J t).ne'))
  intro i j hij
  left
  apply raw_distance
  rintro ⟨l,hl,he,ha⟩
  exact h ⟨l,by omega,he,ha⟩

theorem covariance_distance (J : Cube n → ℝ) (h : ¬ Reach E k (a+b)) :
    iteratedDeriv k (fun t => C (gibbs E J t) a b) 0 = 0 := by
  have sm := (moment_smooth E J a).mul (moment_smooth E J b)
  have z : iteratedDeriv k (fun t => moment E J a t * moment E J b t) 0 = 0 := by
    apply jet_mul (moment_smooth _ _ _) (moment_smooth _ _ _)
    intro i j hij
    by_cases ha : Reach E i a
    · right
      exact moment_distance J (fun hb => h (hij ▸ ha.add hb))
    · exact Or.inl (moment_distance J ha)
  simp_rw [cov_moments, show ∀ x y : ℝ, x - y = x + (-1)*y from fun x y => by ring]
  rw [jet_add (moment_smooth E J _) (contDiff_const.mul sm), moment_distance J h,
    jet_const (-1) sm z, add_zero]

theorem response_distance (J : Cube n → ℝ) {r q : Cube n → ℝ}
    (h : Separated (Reach E k) r q) :
    iteratedDeriv k (fun t => contract (gibbs E J t) r q) 0 = 0 := by
  have sm (i j : Cube n) : Smooth (fun t => C (gibbs E J t) i j) := by
    simp_rw [cov_moments]
    exact (moment_smooth E J _).sub ((moment_smooth E J _).mul (moment_smooth E J _))
  let f := fun i j t => r i * q j * C (gibbs E J t) i j
  have sf (i j) : Smooth (f i j) := contDiff_const.mul (sm i j)
  apply jet_sum (u := fun i t => ∑ j, f i j t) (fun i _ => ContDiff.sum (fun j _ => sf i j))
  intro i _
  apply jet_sum (u := f i) (fun j _ => sf i j)
  intro j _
  have hz : iteratedDeriv k (fun _ : ℝ => (0:ℝ)) 0 = 0 := by
    exact jet_sum (S := (∅ : Finset ℕ)) (u := fun _ _ => (0:ℝ)) (by simp) (by simp)
  by_cases hi : r i = 0
  · simp [f, hi, hz]
  by_cases hj : q j = 0
  · simp [f, hj, hz]
  exact jet_const _ (sm i j) (covariance_distance J (h i j hi hj))

end MBL
