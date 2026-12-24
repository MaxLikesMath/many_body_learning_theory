import MBL.OperatorPosterior
import Mathlib.Analysis.Calculus.Deriv.Prod

/-! Differentiation is with respect to the global inverse temperature t.
The source derivative in FiniteResponse is a separate parameter. -/
noncomputable section
namespace MBL.Orbital
open scoped Matrix
variable {X I : Type} [Fintype X] [Fintype I] [DecidableEq I] (B : Orbital X I)

theorem Q_zero (h : X → ℝ) : B.Q h 0 = 1 := by
  rw [Q, neg_zero, zero_smul, NormedSpace.exp_zero]

theorem Q_flow_aux (h f : X → ℝ) (a b : I) (t : ℝ) :
    HasDerivAt (fun u => (B.op f * B.Q h u) a b)
      (- (B.op (f*h) * B.Q h t) a b) t := by
  simp_rw [Q_spectral, ← op_mul, op, Matrix.of_apply, Pi.mul_apply, ← Finset.sum_neg_distrib]
  apply HasDerivAt.sum
  intro v _
  have he := (((hasDerivAt_id' t).neg.mul_const (h v)).exp.const_mul (f v)).const_mul
    (B.μ v * B.φ a v * B.φ b v)
  convert he using 1
  ring

theorem Q_flow (h : X → ℝ) (a b : I) (t : ℝ) :
    HasDerivAt (fun u => B.Q h u a b) (-(B.op h * B.Q h t) a b) t := by
  have h1 : B.op 1 = 1 := map_one B.representation
  simpa only [h1, one_mul] using B.Q_flow_aux h 1 a b t

theorem R_flow (h : X → ℝ) (t : ℝ) :
    HasDerivAt (B.R h) (-(B.op h *ᵥ B.R h t)) t := by
  apply hasDerivAt_pi.mpr
  intro a
  have he := B.Q_flow h a B.unit t
  simp_rw [Q_column, Matrix.mul_apply, Q_column] at he
  exact he

theorem Q_jet (h : X → ℝ) (k : ℕ) (a b : I) :
    iteratedDeriv k (fun t => B.Q h t a b) =
      fun t => (-1:ℝ)^k * ((B.op h)^k * B.Q h t) a b := by
  induction k with
  | zero => simp
  | succ k ih =>
    rw [iteratedDeriv_succ, ih]
    funext t
    have hd := (B.Q_flow_aux h (h^k) a b t).const_mul ((-1:ℝ)^k)
    rw [← pow_succ, op_pow, op_pow] at hd
    rw [hd.deriv, pow_succ (-1:ℝ)]
    ring

theorem Q_at_zero (h : X → ℝ) (k : ℕ) (a b : I) :
    iteratedDeriv k (fun t => B.Q h t a b) 0 = (-1:ℝ)^k * ((B.op h)^k) a b := by
  simp only [Q_jet, Q_zero, mul_one]

theorem R_at_zero (h : X → ℝ) (k : ℕ) (a : I) :
    iteratedDeriv k (fun t => B.R h t a) 0 =
      (-1:ℝ)^k * ((B.op h)^k) a B.unit := by
  simpa only [Q_column] using B.Q_at_zero h k a B.unit

end MBL.Orbital
