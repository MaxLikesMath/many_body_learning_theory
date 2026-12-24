import MBL.OrbitalExistence
import MBL.FiniteLeading

/-! A genuinely nonbinary test. Modes 1 and 2 live on three atomic states,
with nonuniform reference probabilities. The atom also composes with a bit. -/
noncomputable section
namespace MBL.AtomicExamples
open Orbital
def prob : Fin 3 → ℝ := ![1/3, 1/2, 1/6]
def phi : Fin 3 → Fin 3 → ℝ := ![![1,1,1], ![-1,0,2], ![1,-1,1]]

def tri : Orbital (Fin 3) (Fin 3) where
  labels := Equiv.refl _
  μ := prob
  pos := by intro x; fin_cases x <;> norm_num [prob]
  φ := phi
  unit := 0
  constant := by intro x; fin_cases x <;> norm_num [phi]
  orth := by
    intro i j
    fin_cases i <;> fin_cases j <;> norm_num [Fin.sum_univ_succ, phi, prob] <;> simp (config := {decide := true})

/-- Squaring the first nonconstant mode generates all three modes. -/
theorem three_coefficients : ∀ a, tri.tensor 1 1 a = 1 := by
  intro a
  fin_cases a <;> norm_num [tensor, tri, prob, phi, Fin.sum_univ_succ]

theorem three_terms (x : Fin 3) :
    tri.φ 1 x * tri.φ 1 x = tri.φ 0 x + tri.φ 1 x + tri.φ 2 x := by
  rw [tri.multiply]
  simp [Fin.sum_univ_succ, three_coefficients, add_assoc]

def L : Matrix (Fin 3) (Fin 3) ℝ := !![0,1,0; 1,1,1; 0,1,0]

theorem matrix_test : tri.op (tri.φ 1) = L := by
  ext a b
  fin_cases a <;> fin_cases b <;>
    norm_num [op, tri, phi, prob, L, Matrix.of_apply, Fin.sum_univ_succ]

theorem moment_test :
    iteratedDeriv 2 (fun t => tri.R (tri.φ 1) t 2) 0 = 1 := by
  rw [R_at_zero, matrix_test, pow_two L, Matrix.mul_apply]
  norm_num [L, Fin.sum_univ_succ, tri]

theorem cov_test :
    iteratedDeriv 1 (fun t => tri.covariance (tri.weight (tri.φ 1) t) 1 2) 0 = -1 := by
  rw [covariance_lead, matrix_test]
  · simp only [minors, show tri.unit = 0 from rfl, Fin.sum_univ_succ]
    simp (config := {decide := true}) [L, Matrix.one_apply]
  · intro m hm
    rw [show m=0 by omega]
    simp (config := {decide := true}) [tri, minors, Matrix.one_apply]

/-- A heterogeneous product of one ternary site and one spin. -/
def Alphabet : Bool → Type
  | false => Fin 3
  | true => Cube 1
instance (i : Bool) : Fintype (Alphabet i) := by cases i <;> unfold Alphabet <;> infer_instance
instance (i : Bool) : DecidableEq (Alphabet i) := by cases i <;> unfold Alphabet <;> infer_instance
def sites : (i : Bool) → Orbital (Alphabet i) (Alphabet i)
  | false => tri
  | true => walsh 1
def combo := product sites
theorem heterogeneous (a b c : (i : Bool) → Alphabet i) :
    combo.tensor a b c = ∏ i, (sites i).tensor (a i) (b i) (c i) :=
  tensor_product sites a b c
end MBL.AtomicExamples
