import MBL.Order

/-! A sufficient spectral condition for exponential order truncation.
The spectrum is that of the centered conditional prediction as a function
of the table. No independence of table bits under the posterior is needed. -/
noncomputable section
namespace MBL
open scoped RealInnerProductSpace
variable {Ω : Type} [Fintype Ω] {s : ℕ} {w : Ω → ℝ}

def budget (b : ℝ) (g : Cube s → ℝ) :=
  ∑ a, b ^ order a * |coeff g a|

theorem gap_identity (w : Ω → ℝ) (f : Ω → ℝ) {U V : Space Ω} (h : U ≤ V) :
    energy w V f - energy w U f =
      ‖orthogonalProjection Uᗮ (orthogonalProjection V (signal w f) : Vec Ω)‖ ^ 2 / mass w := by
  have hp := norm_sq_eq_add_norm_sq_projection
    (orthogonalProjection V (signal w f) : Vec Ω) U
  rw [orthogonalProjection_orthogonalProjection_of_le h, Submodule.norm_coe] at hp
  unfold energy
  rw [hp, add_div]
  ring

theorem mode_norm (hw : ∀ v, 0 ≤ w v) (S : Ω → Cube s) (a : Cube s) :
    ‖embed w (χ a ∘ S)‖ ^ 2 = mass w := by
  rw [← real_inner_self_eq_norm_sq, embed_inner hw]
  apply Finset.sum_congr rfl
  intro v _
  change w v * χ a (S v) * χ a (S v) = w v
  rw [mul_assoc, ← chi_add, xor_self, chi_zero, mul_one]

theorem tail_norm (hw : ∀ v, 0 ≤ w v) (S : Ω → Cube s) (r : ℕ)
    {b : ℝ} (hb : 1 ≤ b) (g : Cube s → ℝ) :
    b^r * ‖orthogonalProjection (modes w S r)ᗮ (embed w (g ∘ S))‖ ≤
      budget b g * √(mass w) := by
  have hb0 : 0 ≤ b := le_trans zero_le_one hb
  rw [embed_expansion, map_sum, budget, Finset.sum_mul]
  refine (mul_le_mul_of_nonneg_left (norm_sum_le _ _) (pow_nonneg hb0 r)).trans ?_
  rw [Finset.mul_sum]
  apply Finset.sum_le_sum
  intro a _
  let V := modes w S r
  let x := embed w (χ a ∘ S)
  change b ^ r * ‖orthogonalProjection Vᗮ (coeff g a • x)‖ ≤ _
  rw [map_smul, norm_smul, Real.norm_eq_abs]
  by_cases h : order a ≤ r
  · have hx : x ∈ V := mode_mem w S h
    have hz : (orthogonalProjection Vᗮ x : Vec Ω) = 0 := by
      rw [orthogonalProjection_orthogonal_val, orthogonalProjection_eq_self_iff.mpr hx, sub_self]
    rw [← Submodule.norm_coe, hz, norm_zero, mul_zero, mul_zero]
    positivity
  · have hp : ‖orthogonalProjection Vᗮ x‖ ≤ √(mass w) := by
      apply Real.le_sqrt_of_sq_le
      have he := norm_sq_eq_add_norm_sq_projection x V
      have hx : ‖x‖ ^ 2 = mass w := mode_norm hw S a
      linarith [sq_nonneg ‖orthogonalProjection V x‖]
    rw [← mul_assoc]
    exact mul_le_mul (mul_le_mul_of_nonneg_right
      (pow_le_pow_right₀ hb (by omega : r ≤ order a)) (abs_nonneg _))
      hp (norm_nonneg _) (by positivity)

theorem tail_bound (hw : ∀ v, 0 ≤ w v) (hm : 0 < mass w)
    (S : Ω → Cube s) (r : ℕ) {b : ℝ} (hb : 1 ≤ b)
    (f : Ω → ℝ) (g : Cube s → ℝ)
    (hp : (orthogonalProjection (observable w S) (signal w f) : Vec Ω) =
      embed w (g ∘ S)) :
    (b^r)^2 * (energy w (observable w S) f - truncated w S r f) ≤ (budget b g)^2 := by
  rw [truncated, gap_identity w f (modes_obs w S r), hp, ← mul_div_assoc,
    div_le_iff₀ hm, ← mul_pow]
  have hb0 : 0 ≤ b := le_trans zero_le_one hb
  have hn := pow_le_pow_left₀ (by positivity) (tail_norm hw S r hb g) 2
  rwa [mul_pow (budget b g), Real.sq_sqrt hm.le] at hn

theorem trace_decay {ι : Type} [Fintype ι] (hw : ∀ v, 0 ≤ w v) (hm : 0 < mass w)
    (S : Ω → Cube s) (r : ℕ) {b A : ℝ} (hb : 1 < b)
    (f : ι → Ω → ℝ) (g : ι → Cube s → ℝ)
    (hp : ∀ i, (orthogonalProjection (observable w S) (signal w (f i)) : Vec Ω) =
      embed w (g i ∘ S))
    (hA : (∑ i, (budget b (g i))^2) ≤ A * captured w S f s) :
    captured w S f s - captured w S f r ≤ (A / (b^r)^2) * captured w S f s := by
  rw [div_mul_eq_mul_div, le_div_iff₀ (pow_pos (pow_pos (lt_trans zero_lt_one hb) r) 2), mul_comm]
  refine le_trans ?_ hA
  unfold captured
  rw [← Finset.sum_sub_distrib, Finset.mul_sum]
  apply Finset.sum_le_sum
  intro i _
  simpa only [truncated, modes_complete] using tail_bound hw hm S r hb.le (f i) (g i) (hp i)
end MBL
