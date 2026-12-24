import MBL.Operator
import MBL.Jets

/-! Real Gibbs posterior with base mass μ. The zeroth orbital is named unit,
so there is no dependence on any numbering of the masks. -/
noncomputable section
namespace MBL.Orbital
open scoped Matrix ContDiff
variable {X I : Type} [Fintype X] [Fintype I] [DecidableEq I] (B : Orbital X I)

def weight (h : X → ℝ) (t : ℝ) (v : X) := B.μ v * Real.exp (-t * h v)
def Z (h : X → ℝ) (t : ℝ) := mass (B.weight h t)
def R (h : X → ℝ) (t : ℝ) (a : I) := ∑ v, B.weight h t v * B.φ a v
def covariance (w : X → ℝ) : Matrix I I ℝ :=
  Matrix.of fun a b => cov w (B.φ a) (B.φ b)

omit [Fintype I] in
theorem Z_pos (h : X → ℝ) (t : ℝ) : 0 < B.Z h t :=
  Finset.sum_pos (fun v _ => mul_pos (B.pos v) (Real.exp_pos _))
    ⟨B.labels B.unit, Finset.mem_univ _⟩

theorem Q_column (h : X → ℝ) (t : ℝ) (a : I) :
    B.Q h t a B.unit = B.R h t a := by
  rw [Q_entry]
  apply Finset.sum_congr rfl
  intro v _
  rw [B.constant, weight]
  ring

theorem Q_symmetric (h : X → ℝ) (t : ℝ) (a b : I) :
    B.Q h t a b = B.Q h t b a := by rw [Q_spectral, B.symmetric]

theorem Q_partition (h : X → ℝ) (t : ℝ) : B.Q h t B.unit B.unit = B.Z h t := by
  rw [Q_column]
  simp [R, Z, mass, B.constant]

theorem moment_vector (h : X → ℝ) (t : ℝ) :
    B.R h t = NormedSpace.exp ℝ ((-t) • B.op h) *ᵥ Pi.single B.unit 1 := by
  rw [Matrix.mulVec_single_one]
  exact funext fun a => (B.Q_column h t a).symm

theorem moment_initial (h : X → ℝ) : B.R h 0 = Pi.single B.unit 1 := by
  rw [moment_vector]
  rw [neg_zero, zero_smul, NormedSpace.exp_zero, Matrix.one_mulVec]

theorem second_moment (h : X → ℝ) (t : ℝ) (a b : I) :
    avg (B.weight h t) (fun v => B.φ a v * B.φ b v) =
    B.Q h t a b / B.Q h t B.unit B.unit := by
  rw [Q_partition, Q_entry]
  unfold avg Z
  congr 1
  apply Finset.sum_congr rfl
  intro v _
  unfold weight
  ring

/-- The posterior covariance is determined by Q alone. -/
theorem covariance_entry (h : X → ℝ) (t : ℝ) (a b : I) :
    B.covariance (B.weight h t) a b =
    B.Q h t a b / B.Q h t B.unit B.unit -
      (B.Q h t a B.unit * B.Q h t B.unit b) / (B.Q h t B.unit B.unit)^2 := by
  rw [covariance, Matrix.of_apply, cov, second_moment, Q_symmetric _ h t B.unit b,
      Q_partition, B.Q_column h t a, B.Q_column h t b, sq, mul_div_mul_comm]
  rfl

def projector (i : I) : Matrix I I ℝ :=
  Matrix.of fun a b => (if a=i then 1 else 0) * (if i=b then 1 else 0)

theorem rank_one (M : Matrix I I ℝ) (i a b : I) :
    (M * projector i * M) a b = M a i * M i b := by
  simp [Matrix.mul_apply, projector, mul_ite, ite_mul]

theorem covariance_matrix (h : X → ℝ) (t : ℝ) :
    B.covariance (B.weight h t) =
    (B.Z h t)⁻¹ • B.Q h t -
      ((B.Z h t)^2)⁻¹ • (B.Q h t * projector B.unit * B.Q h t) := by
  ext a b
  rw [covariance_entry, Q_partition, Matrix.sub_apply, Matrix.smul_apply, Matrix.smul_apply,
    rank_one, smul_eq_mul, smul_eq_mul]
  ring

theorem Q_smooth (h : X → ℝ) (a b : I) : Smooth (fun t => B.Q h t a b) := by
  simp_rw [Q_entry]
  apply ContDiff.sum
  intro v _
  exact contDiff_const.mul (contDiff_id.neg.mul contDiff_const).exp

theorem invZ_smooth (h : X → ℝ) :
    Smooth (fun t => (B.Q h t B.unit B.unit)⁻¹) :=
  (B.Q_smooth h _ _).inv (fun t => by rw [Q_partition]; exact (B.Z_pos h t).ne')

theorem covariance_smooth (h : X → ℝ) (a b : I) :
    Smooth (fun t => B.covariance (B.weight h t) a b) := by
  simp_rw [covariance_entry, div_eq_mul_inv, ← inv_pow]
  exact ((B.Q_smooth h a b).mul (B.invZ_smooth h)).sub
    (((B.Q_smooth h a _).mul (B.Q_smooth h _ b)).mul ((B.invZ_smooth h).pow 2))

end MBL.Orbital
