import MBL.FiniteBasis
import Mathlib.Analysis.Normed.Algebra.MatrixExponential

/-! Multiplication in orbital coordinates. The operator defined by tensor
contraction is a representation of the pointwise algebra of functions. -/
noncomputable section
namespace MBL.Orbital
open scoped Matrix
variable {X I : Type} [Fintype X] [Fintype I] [DecidableEq I] (B : Orbital X I)

def op (h : X → ℝ) : Matrix I I ℝ :=
  Matrix.of fun a b => ∑ x, B.μ x * B.φ a x * B.φ b x * h x

def hamiltonian (J : I → ℝ) : Matrix I I ℝ :=
  Matrix.of fun a b => ∑ c, J c * B.tensor a b c

theorem assembled (J : I → ℝ) : B.hamiltonian J = B.op (B.expand J) := by
  ext a b
  simp only [hamiltonian, op, Matrix.of_apply, tensor, expand, Finset.mul_sum]
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro x _
  apply Finset.sum_congr rfl
  intro c _
  ring

theorem from_coefficients (h : X → ℝ) : B.hamiltonian (B.coef h) = B.op h := by
  rw [assembled, reconstruct]

omit [Fintype I] in
theorem symmetric (h : X → ℝ) (a b : I) : B.op h a b = B.op h b a := by
  apply Finset.sum_congr rfl
  intro x _
  ring

omit [Fintype I] in
theorem factor [DecidableEq X] (h : X → ℝ) :
    B.op h = B.analysis * Matrix.diagonal h * B.synthesis := by
  ext a b
  rw [Matrix.mul_apply]
  apply Finset.sum_congr rfl
  intro x _
  rw [Matrix.mul_diagonal]
  simp only [analysis, synthesis, Matrix.of_apply]
  ring

theorem op_apply (h f : X → ℝ) : B.op h *ᵥ B.coef f = B.coef (h*f) := by
  classical
  rw [factor, ← Matrix.mulVec_mulVec, ← expand_eq, reconstruct, ← Matrix.mulVec_mulVec, coef_eq]
  funext x
  simp [Matrix.mulVec, Matrix.dotProduct, Matrix.diagonal_apply]

omit [Fintype I] in
theorem op_smul (t : ℝ) (h : X → ℝ) : B.op (t • h) = t • B.op h := by
  classical
  rw [factor, factor, Matrix.diagonal_smul, Matrix.mul_smul, Matrix.smul_mul]

theorem op_mul (g h : X → ℝ) : B.op (g*h) = B.op g * B.op h := by
  classical
  rw [factor, factor, factor, Matrix.mul_assoc (B.analysis * _) B.synthesis,
    ← Matrix.mul_assoc B.synthesis, ← Matrix.mul_assoc B.synthesis, rightInverse,
    Matrix.one_mul, ← Matrix.mul_assoc, Matrix.mul_assoc B.analysis (Matrix.diagonal g) (Matrix.diagonal h),
    Matrix.diagonal_mul_diagonal]
  rfl

def representation : (X → ℝ) →+* Matrix I I ℝ where
  toFun := B.op
  map_one' := by
    ext a b
    simpa [op, Matrix.one_apply] using B.orth a b
  map_mul' := B.op_mul
  map_zero' := by ext; simp [op]
  map_add' := by
    intro g h
    ext
    simp [op, mul_add, Finset.sum_add_distrib]

theorem op_pow (h : X → ℝ) (k : ℕ) : B.op (h^k) = (B.op h)^k :=
  map_pow B.representation h k

theorem rep_continuous : Continuous B.representation := by
  apply continuous_matrix
  intro i j
  change Continuous fun h : X → ℝ => ∑ x, B.μ x * B.φ i x * B.φ j x * h x
  exact continuous_finset_sum _ (fun x _ => continuous_const.mul (continuous_apply x))

theorem exp_pointwise (h : X → ℝ) :
    NormedSpace.exp ℝ h = fun x => Real.exp (h x) := by
  funext x
  rw [Real.exp_eq_exp_ℝ]
  exact NormedSpace.map_exp ℝ (Pi.evalRingHom (fun _ : X => ℝ) x) (continuous_apply x) h

section Norm
attribute [local instance] Matrix.linftyOpNormedRing Matrix.linftyOpNormedAlgebra

theorem op_exp (h : X → ℝ) :
    NormedSpace.exp ℝ (B.op h) = B.op (fun x => Real.exp (h x)) := by
  rw [← exp_pointwise]
  exact (NormedSpace.map_exp ℝ B.representation B.rep_continuous h).symm
end Norm

/-- The actual matrix exponential from Mathlib. -/
def Q (h : X → ℝ) (t : ℝ) := NormedSpace.exp ℝ ((-t) • B.op h)

theorem Q_spectral (h : X → ℝ) (t : ℝ) :
    B.Q h t = B.op (fun x => Real.exp (-t * h x)) := by
  unfold Q
  rw [← op_smul, op_exp]
  rfl

theorem Q_tensor (J : I → ℝ) (t : ℝ) :
    B.Q (B.expand J) t = NormedSpace.exp ℝ ((-t) • B.hamiltonian J) := by
  rw [assembled]; rfl

theorem Q_entry (h : X → ℝ) (t : ℝ) (a b : I) :
    B.Q h t a b = ∑ x, B.μ x * B.φ a x * B.φ b x * Real.exp (-t*h x) := by
  rw [Q_spectral]; rfl

end MBL.Orbital
