import MBL.Interpreter
import Mathlib.LinearAlgebra.Matrix.NonsingularInverse

/-! Finite weighted orbital bases. The equivalence witnesses equal dimensions.
Only orthonormality and a constant orbital are supplied. Inversion is proved. -/
noncomputable section
namespace MBL
open scoped Matrix

structure Orbital (X I : Type) [Fintype X] [DecidableEq I] where
  labels : I ≃ X
  μ : X → ℝ
  pos : ∀ x, 0 < μ x
  φ : I → X → ℝ
  unit : I
  constant : ∀ x, φ unit x = 1
  orth : ∀ a b, (∑ x, μ x * φ a x * φ b x) = if a = b then 1 else 0

namespace Orbital
variable {X I : Type} [Fintype X] [DecidableEq I] (B : Orbital X I)

theorem normalized : ∑ x, B.μ x = 1 := by
  simpa [B.constant] using B.orth B.unit B.unit

def coef (f : X → ℝ) (a : I) := ∑ x, B.μ x * B.φ a x * f x
def analysis : Matrix I X ℝ := Matrix.of fun a x => B.μ x * B.φ a x
def synthesis : Matrix X I ℝ := Matrix.of fun x a => B.φ a x

theorem leftInverse : B.analysis * B.synthesis = 1 := by
  ext a b
  rw [Matrix.mul_apply, Matrix.one_apply]
  exact B.orth a b

variable [Fintype I]
def expand (r : I → ℝ) (x : X) := ∑ a, r a * B.φ a x

theorem rightInverse [DecidableEq X] : B.synthesis * B.analysis = 1 :=
  (Matrix.mul_eq_one_comm_of_equiv B.labels).mp B.leftInverse

omit [Fintype I] in
theorem coef_eq (f : X → ℝ) : B.coef f = B.analysis *ᵥ f := rfl

theorem expand_eq (r : I → ℝ) : B.expand r = B.synthesis *ᵥ r := by
  funext x
  simp [expand, Matrix.mulVec, Matrix.dotProduct, synthesis, mul_comm]

@[simp] theorem reconstruct (f : X → ℝ) : B.expand (B.coef f) = f := by
  classical
  rw [expand_eq, coef_eq, Matrix.mulVec_mulVec, rightInverse, Matrix.one_mulVec]

@[simp] theorem recover (r : I → ℝ) : B.coef (B.expand r) = r := by
  rw [expand_eq, coef_eq, Matrix.mulVec_mulVec, leftInverse, Matrix.one_mulVec]

def tensor (a b c : I) := ∑ x, B.μ x * B.φ a x * B.φ b x * B.φ c x

omit [Fintype I] in
theorem tensor_coef (a b : I) : B.tensor a b = B.coef (fun x => B.φ a x * B.φ b x) := by
  funext c
  apply Finset.sum_congr rfl
  intro x _
  ring

theorem multiply (a b : I) (x : X) :
    B.φ a x * B.φ b x = ∑ c, B.tensor a b c * B.φ c x := by
  rw [tensor_coef]
  exact (congrFun (B.reconstruct (fun v => B.φ a v * B.φ b v)) x).symm

omit [Fintype I] in
theorem tensor_unit (a b : I) : B.tensor a b B.unit = if a = b then 1 else 0 := by
  simpa [tensor, B.constant] using B.orth a b

section Product
variable {D : Type} [Fintype D] [DecidableEq D]
  {A K : D → Type} [∀ d, Fintype (A d)] [∀ d, DecidableEq (K d)]

omit [DecidableEq D] in
theorem prod_delta (a b : ∀ d, K d) :
    (∏ d, if a d = b d then (1 : ℝ) else 0) = if a = b then 1 else 0 := by
  by_cases h : a = b
  · subst b; simp
  · rw [if_neg h]
    obtain ⟨i, hi⟩ : ∃ i, a i ≠ b i := by
      by_contra! hc
      exact h (funext hc)
    exact Finset.prod_eq_zero (Finset.mem_univ i) (if_neg hi)

/-- The alphabets, reference laws and orbitals can differ at every site. -/
def product (L : ∀ d, Orbital (A d) (K d)) : Orbital (∀ d, A d) (∀ d, K d) where
  labels := Equiv.piCongrRight (fun d => (L d).labels)
  μ := fun x => ∏ d, (L d).μ (x d)
  pos := fun x => Finset.prod_pos (fun d _ => (L d).pos (x d))
  φ := fun a x => ∏ d, (L d).φ (a d) (x d)
  unit := fun d => (L d).unit
  constant := by intro x; simp only [constant, Finset.prod_const_one]
  orth := by
    intro a b
    simp_rw [← Finset.prod_mul_distrib]
    rw [← Fintype.prod_sum (fun d v => (L d).μ v * (L d).φ (a d) v * (L d).φ (b d) v)]
    simp_rw [orth]
    exact prod_delta a b

theorem tensor_product (L : ∀ d, Orbital (A d) (K d)) (a b c : ∀ d, K d) :
    (product L).tensor a b c = ∏ d, (L d).tensor (a d) (b d) (c d) := by
  simp only [tensor, product, ← Finset.prod_mul_distrib]
  exact (Fintype.prod_sum (fun d v => (L d).μ v * (L d).φ (a d) v *
    (L d).φ (b d) v * (L d).φ (c d) v)).symm
end Product
end Orbital
end MBL
