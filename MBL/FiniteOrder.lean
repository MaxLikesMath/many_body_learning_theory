import MBL.FiniteResponse
import MBL.Tail

/-! Projection and truncation for general state tables. A mode is charged
its actual posterior norm, since nonbinary orbitals need not have modulus one. -/
noncomputable section
namespace MBL.Orbital
open scoped RealInnerProductSpace

section Product
variable {D : Type} [Fintype D] [DecidableEq D] {A K : D → Type}
  [∀ d, Fintype (A d)] [∀ d, DecidableEq (K d)]

def interactionOrder (L : ∀ d, Orbital (A d) (K d)) (a : ∀ d, K d) :=
  (Finset.univ.filter fun d => a d ≠ (L d).unit).card

omit [DecidableEq D] in
theorem order_bound (L : ∀ d, Orbital (A d) (K d)) (a : ∀ d, K d) :
    interactionOrder L a ≤ Fintype.card D :=
  Finset.card_filter_le _ _
end Product

variable {Ω Y P : Type} [Fintype Ω] [Fintype Y] [Fintype P] [DecidableEq P]
  (A : Orbital Y P) (degree : P → ℕ) (w : Ω → ℝ) (S : Ω → Y)

def low (r : ℕ) : Space Ω :=
  Submodule.span ℝ {v | ∃ a, degree a ≤ r ∧ v = embed w (A.φ a ∘ S)}

omit [Fintype P] in
theorem low_le {i j : ℕ} (h : i ≤ j) : A.low degree w S i ≤ A.low degree w S j := by
  apply Submodule.span_mono
  rintro _ ⟨a,ha,rfl⟩
  exact ⟨a,ha.trans h,rfl⟩

omit [Fintype P] in
theorem low_obs (r : ℕ) : A.low degree w S r ≤ observable w S := by
  apply Submodule.span_le.mpr
  rintro _ ⟨a,_,rfl⟩
  exact obs_mem w S (A.φ a)

omit [Fintype P] in
theorem low_mem {a : P} {r : ℕ} (h : degree a ≤ r) :
    embed w (A.φ a ∘ S) ∈ A.low degree w S r :=
  Submodule.subset_span ⟨a,h,rfl⟩

omit [Fintype Ω] in
theorem embed_expansion (g : Y → ℝ) :
    embed w (g ∘ S) = ∑ a, A.coef g a • embed w (A.φ a ∘ S) := by
  apply PiLp.ext
  intro v
  let p := PiLp.projₗ 2 (𝕜 := ℝ) (fun _ : Ω => ℝ) v
  change _ = p (∑ a, A.coef g a • embed w (A.φ a ∘ S))
  rw [map_sum]
  simp_rw [map_smul, smul_eq_mul]
  change √(w v) * g (S v) = ∑ a, A.coef g a * (√(w v) * A.φ a (S v))
  conv_lhs => rw [← A.reconstruct g]
  unfold expand
  rw [Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro a _
  ring

theorem complete {m : ℕ} (hd : ∀ a, degree a ≤ m) :
    A.low degree w S m = observable w S := by
  apply le_antisymm (A.low_obs degree w S m)
  apply Submodule.span_le.mpr
  rintro _ ⟨g,rfl⟩
  change embed w (g ∘ S) ∈ A.low degree w S m
  rw [A.embed_expansion]
  exact Submodule.sum_mem _ (fun a _ => Submodule.smul_mem _ _ (A.low_mem degree w S (hd a)))

omit [Fintype P] in
theorem truncation (hm : 0 ≤ mass w) (f : Ω → ℝ) {i j : ℕ} (h : i ≤ j) :
    0 ≤ energy w (A.low degree w S i) f ∧
    energy w (A.low degree w S i) f ≤ energy w (A.low degree w S j) f ∧
    energy w (A.low degree w S j) f ≤ energy w (observable w S) f :=
  ⟨div_nonneg (sq_nonneg _) hm, energy_le hm (A.low_le degree w S h) f,
   energy_le hm (A.low_obs degree w S j) f⟩

def spectralBudget (b : ℝ) (g : Y → ℝ) :=
  ∑ a, b ^ degree a * |A.coef g a| * ‖embed w (A.φ a ∘ S)‖

theorem tail_norm (r : ℕ) {b : ℝ} (hb : 1 ≤ b) (g : Y → ℝ) :
    b^r * ‖orthogonalProjection (A.low degree w S r)ᗮ (embed w (g ∘ S))‖ ≤
      A.spectralBudget degree w S b g := by
  have hb0 : 0 ≤ b := le_trans zero_le_one hb
  rw [A.embed_expansion, map_sum, spectralBudget]
  refine (mul_le_mul_of_nonneg_left (norm_sum_le _ _) (pow_nonneg hb0 r)).trans ?_
  rw [Finset.mul_sum]
  apply Finset.sum_le_sum
  intro a _
  let V := A.low degree w S r
  let x := embed w (A.φ a ∘ S)
  change b ^ r * ‖orthogonalProjection Vᗮ (A.coef g a • x)‖ ≤ _
  rw [map_smul, norm_smul, Real.norm_eq_abs]
  by_cases h : degree a ≤ r
  · have hx : x ∈ V := A.low_mem degree w S h
    have hz : (orthogonalProjection Vᗮ x : Vec Ω) = 0 := by
      rw [orthogonalProjection_orthogonal_val, orthogonalProjection_eq_self_iff.mpr hx, sub_self]
    rw [← Submodule.norm_coe, hz, norm_zero, mul_zero, mul_zero]
    positivity
  · have hp : ‖orthogonalProjection Vᗮ x‖ ≤ ‖x‖ := by
      have he := norm_sq_eq_add_norm_sq_projection x V
      nlinarith [sq_nonneg ‖orthogonalProjection V x‖, norm_nonneg x,
        norm_nonneg (orthogonalProjection Vᗮ x)]
    rw [← mul_assoc]
    exact mul_le_mul (mul_le_mul_of_nonneg_right
      (pow_le_pow_right₀ hb (by omega : r ≤ degree a)) (abs_nonneg _))
      hp (norm_nonneg _) (by positivity)

theorem tail_bound (hm : 0 < mass w) (r : ℕ) {b : ℝ} (hb : 1 ≤ b)
    (f : Ω → ℝ) (g : Y → ℝ)
    (hp : (orthogonalProjection (observable w S) (signal w f) : Vec Ω) = embed w (g ∘ S)) :
    (b^r)^2 * (energy w (observable w S) f - energy w (A.low degree w S r) f)
      ≤ (A.spectralBudget degree w S b g)^2 / mass w := by
  rw [gap_identity w f (A.low_obs degree w S r), hp, ← mul_div_assoc, ← mul_pow]
  have hb0 : 0 ≤ b := le_trans zero_le_one hb
  exact div_le_div_of_nonneg_right
    (pow_le_pow_left₀ (by positivity) (A.tail_norm degree w S r hb g) 2) hm.le

theorem trace_decay {ι : Type} [Fintype ι] (hm : 0 < mass w) (r : ℕ)
    {b c : ℝ} (hb : 1 < b) (f : ι → Ω → ℝ) (g : ι → Y → ℝ)
    (hp : ∀ i, (orthogonalProjection (observable w S) (signal w (f i)) : Vec Ω) =
      embed w (g i ∘ S))
    (hc : (∑ i, (A.spectralBudget degree w S b (g i))^2 / mass w) ≤
      c * ∑ i, energy w (observable w S) (f i)) :
    (∑ i, energy w (observable w S) (f i)) - (∑ i, energy w (A.low degree w S r) (f i))
      ≤ (c / (b^r)^2) * ∑ i, energy w (observable w S) (f i) := by
  rw [div_mul_eq_mul_div, le_div_iff₀ (pow_pos (pow_pos (lt_trans zero_lt_one hb) r) 2), mul_comm]
  refine le_trans ?_ hc
  rw [← Finset.sum_sub_distrib, Finset.mul_sum]
  exact Finset.sum_le_sum (fun i _ => A.tail_bound degree w S hm r hb.le (f i) (g i) (hp i))
end MBL.Orbital
