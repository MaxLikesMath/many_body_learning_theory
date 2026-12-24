import MBL.Interpreter
import Mathlib.Analysis.InnerProductSpace.Projection
import Mathlib.Analysis.InnerProductSpace.PiL2

/-! Weighted least squares in the finite posterior Hilbert space.
Using projections avoids any invertibility hypothesis on mode Gram matrices. -/
noncomputable section
namespace MBL
open scoped RealInnerProductSpace
variable {Ω : Type} [Fintype Ω]
abbrev Vec (Ω : Type) := EuclideanSpace ℝ Ω
abbrev Space (Ω : Type) [Fintype Ω] := Submodule ℝ (Vec Ω)

def embed (w f : Ω → ℝ) : Vec Ω := (WithLp.equiv 2 _).symm (fun x => √(w x) * f x)
def center (w f : Ω → ℝ) (x : Ω) := f x - avg w f
def signal (w f : Ω → ℝ) := embed w (center w f)
def energy (w : Ω → ℝ) (V : Space Ω) (f : Ω → ℝ) : ℝ :=
  ‖orthogonalProjection V (signal w f)‖ ^ 2 / mass w

theorem embed_inner {w : Ω → ℝ} (hw : ∀ x, 0 ≤ w x) (f g : Ω → ℝ) :
    ⟪embed w f, embed w g⟫ = ∑ v, w v * f v * g v := by
  rw [PiLp.inner_apply]
  apply Finset.sum_congr rfl
  intro v _
  rw [RCLike.inner_apply, conj_trivial]
  change (√(w v) * f v) * (√(w v) * g v) = _
  calc
    _ = (√(w v) * √(w v)) * f v * g v := by ring
    _ = _ := by rw [Real.mul_self_sqrt (hw v)]

theorem centered_sum {w : Ω → ℝ} (hm : mass w ≠ 0) (f : Ω → ℝ) :
    ∑ v, w v * center w f v = 0 := by
  simp only [center, mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul]
  unfold avg
  change _ - mass w * (_ / mass w) = 0
  rw [mul_div_cancel₀ _ hm, sub_self]

theorem signal_cov {w : Ω → ℝ} (hw : ∀ x, 0 ≤ w x) (hm : mass w ≠ 0)
    (f g : Ω → ℝ) : ⟪signal w f, signal w g⟫ / mass w = cov w f g := by
  unfold signal
  rw [embed_inner hw]
  simp_rw [show ∀ x, w x * center w f x * center w g x =
    w x * (f x * g x) - w x * f x * avg w g - w x * center w g x * avg w f
    from fun x => by unfold center; ring]
  simp only [Finset.sum_sub_distrib, ← Finset.sum_mul, centered_sum hm, zero_mul, sub_zero]
  unfold cov avg
  ring

theorem signal_contract {n : ℕ} {w : Cube n → ℝ} (hw : ∀ v, 0 ≤ w v)
    (hm : mass w ≠ 0) (r q : Cube n → ℝ) :
    ⟪signal w (synth r), signal w (synth q)⟫ / mass w = contract w r q :=
  (signal_cov hw hm _ _).trans (cov_contract _ _ _)

theorem energy_le {w : Ω → ℝ} (hm : 0 ≤ mass w) {V W : Space Ω}
    (h : V ≤ W) (f : Ω → ℝ) : energy w V f ≤ energy w W f := by
  unfold energy
  apply div_le_div_of_nonneg_right _ hm
  have he := norm_sq_eq_add_norm_sq_projection (orthogonalProjection W (signal w f) : Vec Ω) V
  rw [orthogonalProjection_orthogonalProjection_of_le h] at he
  exact le_of_le_of_eq (le_add_of_nonneg_right (sq_nonneg _)) he.symm

theorem energy_exact {w : Ω → ℝ} (hw : ∀ v, 0 ≤ w v) (hm : mass w ≠ 0)
    {V : Space Ω} {f : Ω → ℝ} (h : signal w f ∈ V) :
    energy w V f = cov w f f := by
  unfold energy
  rw [← signal_cov hw hm, real_inner_self_eq_norm_sq]
  have hp := (orthogonalProjection_eq_self_iff (K := V)).mpr h
  rw [← Submodule.norm_coe, hp]

/-- All table functions, including interactions between different examples. -/
def observable {A : Type} (w : Ω → ℝ) (S : Ω → A) : Space Ω :=
  Submodule.span ℝ (Set.range (fun g : A → ℝ => embed w (g ∘ S)))

theorem obs_mem {A : Type} (w : Ω → ℝ) (S : Ω → A) (g : A → ℝ) :
    embed w (g ∘ S) ∈ observable w S :=
  Submodule.subset_span (Set.mem_range_self g)

theorem obs_le {A B : Type} (w : Ω → ℝ) {S : Ω → A} {P : Ω → B}
    (p : B → A) (h : ∀ v, S v = p (P v)) : observable w S ≤ observable w P := by
  apply Submodule.span_le.mpr
  rintro _ ⟨g,rfl⟩
  rw [show S = p ∘ P from funext h]
  exact obs_mem w P (g ∘ p)

theorem projection_test {A : Type} {w : Ω → ℝ} {S : Ω → A} {u y : Vec Ω}
    (hy : y ∈ observable w S) (ho : ∀ g : A → ℝ, ⟪u-y,embed w (g ∘ S)⟫ = 0) :
    (orthogonalProjection (observable w S) u : Vec Ω) = y := by
  apply eq_orthogonalProjection_of_mem_of_inner_eq_zero hy
  intro z hz
  induction hz using Submodule.span_induction with
  | mem x hx => obtain ⟨g,rfl⟩ := hx; exact ho g
  | zero => simp
  | add x y _ _ hx hy => rw [inner_add_right,hx,hy,add_zero]
  | smul r x _ hx => rw [real_inner_smul_right,hx,mul_zero]
end MBL
