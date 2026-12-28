import MBL.Scale.Consequences

/-! Additional selection rules, the separator corollary, and the
off-diagonal estimator from the structure and scale note. -/
noncomputable section
namespace MBL.Scale
open scoped Matrix RealInnerProductSpace
variable {X Y Z V J : Type} [Fintype X] [Fintype Y] [Fintype Z] [Fintype V] [Fintype J]

/-- Products of shift eigenfunctions have zero mean unless their phases cancel. -/
theorem phase_selection (e : Equiv.Perm X) (P : X → ℝ) (hp : ∀ x, P (e x) = P x)
    (f : J → X → ℂ) (z : J → ℂ) (h : ∀ j x, f j (e x) = z j * f j x)
    (hz : ∏ j, z j ≠ 1) : ∑ x, (P x : ℂ) * ∏ j, f j x = 0 := by
  have a := Equiv.sum_comp e (fun x => (P x : ℂ) * ∏ j, f j x)
  simp only [hp, h, Finset.prod_mul_distrib] at a
  simp_rw [mul_left_comm (P _ : ℂ) (∏ j, z j), ← Finset.mul_sum] at a
  exact (mul_eq_zero.mp (show ((∏ j, z j)-1) * (∑ x, (P x : ℂ) * ∏ j, f j x) = 0 by
    rw [sub_mul, one_mul, a, sub_self])).resolve_left (sub_ne_zero.mpr hz)

/-- Expand a monomial in a finite frequency dictionary. Each frequency
in the resulting sum uses exactly one dictionary entry per factor. -/
theorem frequency_product [DecidableEq J] (c : J → X → ℂ) (ω : X → ℂ) (d : ℂ) :
    ∏ j, (∑ i, c j i * Complex.exp (ω i*d)) =
      ∑ a : J → X, (∏ j, c j (a j)) * Complex.exp ((∑ j, ω (a j))*d) := by
  rw [Fintype.prod_sum (fun j i => c j i * Complex.exp (ω i*d))]
  simp only [Finset.prod_mul_distrib, Finset.sum_mul, Complex.exp_sum]

theorem projected_score (W : Space X) (u score : Vec X) (h : score ∈ W) :
    ⟪u,score⟫ = ⟪(orthogonalProjection W u : Vec X),score⟫ := by
  have e := orthogonalProjection_inner_eq_zero (K := W) u score h
  rwa [inner_sub_left, sub_eq_zero] at e

/-- All program differences read only X. Matching the Y-rule's conditional
means on Z suffices to match the entire posterior. -/
theorem separator_posterior (p : Z → ℝ) (l : Z → X → ℝ) (r : Z → Y → ℝ)
    (g : V → X → Y → ℝ) (v₀ : V) (d : V → X → ℝ)
    (hg : ∀ v x y, g v x y - g v₀ x y = d v x)
    (f : Y → ℝ) (hf : ∀ z, ∑ y, r z y * f y = 0)
    {w : V → ℝ} (hw : ∀ v, 0 < w v) {t : ℝ} (ht : t ≠ 0) :
    prob (tilt w (fun v => ∑ z, ∑ x, ∑ y,
      p z * l z x * r z y * f y * g v x y) t) = prob w := by
  rw [unchanged hw v₀ _ ht]
  intro v
  apply sub_eq_zero.mp
  simp only [← Finset.sum_sub_distrib, ← mul_sub, hg]
  refine Finset.sum_eq_zero fun z _ => Finset.sum_eq_zero fun x _ => ?_
  simp_rw [← Finset.sum_mul, mul_assoc (p z * l z x), ← Finset.mul_sum, hf, mul_zero, zero_mul]

theorem approximate_response (F : Vec X →L[ℝ] Vec Y) (M L : Vec Z →L[ℝ] Vec X)
    {t ε : ℝ} (ht : 0 ≤ t) (he : ‖M-L‖ ≤ ε) :
    ‖t • F.comp M - t • F.comp L‖ ≤ t * ‖F‖ * ε := by
  have e : F.comp M - F.comp L = F.comp (M-L) := by ext; simp
  have d : t • F.comp M - t • F.comp L = t • (F.comp M - F.comp L) := by
    ext
    simp [mul_sub]
  rw [d, e]
  refine (norm_smul_le t (F.comp (M-L))).trans ?_
  rw [Real.norm_eq_abs, abs_of_nonneg ht, mul_assoc]
  exact mul_le_mul_of_nonneg_left ((F.opNorm_comp_le _).trans
    (mul_le_mul_of_nonneg_left he (norm_nonneg _))) ht

/-- Pairwise factorization of the cross moments is enough for unbiasedness.
The observations can be arbitrary real modes on a joint sample space. -/
theorem unbiased (P : X → ℝ) (u : J → X → ℝ) (m : ℝ) (hn : 2 ≤ Fintype.card J)
    (h : ∀ i j, i ≠ j → ∑ x, P x * (u i x * u j x) = m^2) :
    ∑ x, P x * (((∑ i, u i x)^2 - ∑ i, u i x ^ 2) /
      ((Fintype.card J : ℝ)*(Fintype.card J-1))) = m^2 := by
  classical
  have a (x : X) : (∑ i, u i x)^2 - ∑ i, u i x ^ 2 =
      ∑ i, ∑ j ∈ Finset.univ.erase i, u i x * u j x := by
    rw [sq, Finset.sum_mul, ← Finset.sum_sub_distrib]
    apply Finset.sum_congr rfl
    intro i _
    rw [Finset.mul_sum, ← Finset.add_sum_erase _ _ (Finset.mem_univ i), sq]
    ring
  have hn' : (2:ℝ) ≤ Fintype.card J := by exact_mod_cast hn
  have e (i : J) : ∑ x, P x * (∑ j ∈ Finset.univ.erase i, u i x * u j x) =
      ((Fintype.card J:ℝ)-1)*m^2 := by
    simp only [Finset.mul_sum]
    rw [Finset.sum_comm]
    rw [Finset.sum_congr rfl (fun j hj => h i j (Finset.mem_erase.mp hj).1.symm),
      Finset.sum_const, Finset.card_erase_of_mem (Finset.mem_univ i),
      Finset.card_univ, nsmul_eq_mul, Nat.cast_sub (by omega : 1 ≤ Fintype.card J), Nat.cast_one]
  simp_rw [a, ← mul_div_assoc, ← Finset.sum_div]
  simp only [Finset.mul_sum] at e ⊢
  rw [Finset.sum_comm]
  simp only [e, Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
  rw [← mul_assoc, mul_div_cancel_left₀ _ (by
    exact mul_ne_zero (by linarith) (by linarith))]

end MBL.Scale
