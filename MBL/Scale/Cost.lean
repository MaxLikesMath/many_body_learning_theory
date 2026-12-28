import MBL.Scale.Source
import Mathlib.MeasureTheory.Integral.FundThmCalculus

/-! Propositions 13 and 15. The weights already include the baseline
energy. The path parameter runs from 0 to 1, even for a signed score. -/
noncomputable section
namespace MBL.Scale
open scoped RealInnerProductSpace Matrix
variable {V X I K : Type} [Fintype V] [Nonempty V] {w : V → ℝ}

def kl (p q : V → ℝ) := ∑ v, p v * Real.log (p v / q v)
def symKL (p q : V → ℝ) := kl p q + kl q p

theorem prob_sum (hw : ∀ v, 0 < w v) : ∑ v, prob w v = 1 := by
  unfold prob
  rw [← Finset.sum_div]
  exact div_self (massPositive hw).ne'

omit [Nonempty V] in
theorem prob_avg (w f : V → ℝ) : ∑ v, prob w v * f v = avg w f := by
  simp only [prob, avg, div_mul_eq_mul_div, Finset.sum_div]

theorem cost_endpoint (hw : ∀ v, 0 < w v) (g : V → ℝ) (t : ℝ) :
    symKL (prob (tilt w g t)) (prob w) = t * (avg (tilt w g t) g - avg w g) := by
  let z := Real.log (mass w) - Real.log (mass (tilt w g t))
  have rev (v : V) : Real.log (prob w v / prob (tilt w g t) v) = -(t * g v + z) := by
    rw [← inv_div, Real.log_inv, logRatio hw]
  have e (a : V → ℝ) (ha : ∀ v, 0 < a v) :
      ∑ v, prob a v * (t * g v + z) = t * avg a g + z := by
    simp_rw [mul_add, Finset.sum_add_distrib, ← Finset.sum_mul, prob_sum ha, one_mul,
      mul_left_comm (prob a _) t, ← Finset.mul_sum, prob_avg]
  unfold symKL kl
  simp_rw [rev, logRatio hw, mul_neg, Finset.sum_neg_distrib]
  rw [e _ (tiltPositive hw g t), e _ hw]
  ring

def path (w g : V → ℝ) (t u : ℝ) := tilt w g (u*t)

theorem path_deriv (hw : ∀ v, 0 < w v) (g : V → ℝ) (t u : ℝ) :
    HasDerivAt (fun x => avg (path w g t x) g)
      (cov (path w g t u) g g * t) u := by
  have e : (fun x => avg (path w g t x) g) =
      (fun h => avg (tilt (path w g t u) g h) g) ∘ (fun x => (x-u)*t) := by
    funext x
    apply congrArg (fun a => avg a g)
    funext v
    simp only [tilt, path, mul_assoc, ← Real.exp_add]
    congr 2
    ring
  rw [e]
  have hd := tilt_deriv (path w g t u) g g (massPositive (tiltPositive hw g (u*t))).ne'
  have h := ((hasDerivAt_id' u).sub_const u).mul_const t
  rw [one_mul] at h
  rw [show (0:ℝ) = (u-u)*t by ring] at hd
  exact hd.comp u h

theorem continuousVariance (hw : ∀ v, 0 < w v) (g : V → ℝ) (t : ℝ) :
    Continuous (fun u => cov (path w g t u) g g) := by
  have cont (f : V → ℝ) : Continuous (fun u => avg (path w g t u) f) := by
    unfold avg
    apply Continuous.div
    · unfold path tilt
      fun_prop
    · unfold mass path tilt
      fun_prop
    · exact fun u => (massPositive (tiltPositive hw g (u*t))).ne'
  exact (cont _).sub ((cont g).mul (cont g))

theorem cost_integral (hw : ∀ v, 0 < w v) (g : V → ℝ) (t : ℝ) :
    symKL (prob (tilt w g t)) (prob w) = t^2 * ∫ u in (0:ℝ)..1, cov (path w g t u) g g := by
  have h := intervalIntegral.integral_eq_sub_of_hasDerivAt (a := (0:ℝ)) (b := 1)
    (fun u _ => path_deriv hw g t u)
    (((continuousVariance hw g t).mul continuous_const).intervalIntegrable 0 1)
  rw [intervalIntegral.integral_mul_const, show path w g t 1 = tilt w g t by simp [path],
    show path w g t 0 = w by funext v; simp [path, tilt]] at h
  rw [cost_endpoint hw, ← h]
  ring

theorem cost_bound (hw : ∀ v, 0 < w v) (g : V → ℝ) (t b : ℝ)
    (hb : ∀ u ∈ Set.Icc (0:ℝ) 1, cov (path w g t u) g g ≤ b) :
    symKL (prob (tilt w g t)) (prob w) ≤ t^2 * b := by
  have h := intervalIntegral.integral_mono_on (μ := MeasureTheory.volume) (g := fun _ => b) zero_le_one
    ((continuousVariance hw g t).intervalIntegrable _ _) intervalIntegrable_const hb
  rw [cost_integral hw]
  apply mul_le_mul_of_nonneg_left _ (sq_nonneg _)
  simpa using h

/-- Centering around any fixed constant bounds the variance. -/
theorem variance_le (hw : ∀ v, 0 < w v) (g : V → ℝ) (c b : ℝ)
    (h : ∀ v, (g v - c)^2 ≤ b) : cov w g g ≤ b := by
  have e : ∑ v, prob w v * (g v - c)^2 ≤ ∑ v, prob w v * b :=
    Finset.sum_le_sum fun v _ => mul_le_mul_of_nonneg_left (h v)
      (div_pos (hw v) (massPositive hw)).le
  simp_rw [show ∀ v, prob w v * (g v - c)^2 = prob w v * (g v * g v) -
    prob w v * g v * (2*c) + prob w v * c^2 from fun v => by ring,
    Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.sum_mul, prob_sum hw, prob_avg] at e
  unfold cov
  nlinarith [sq_nonneg (avg w g - c)]

theorem cost_uniform (hw : ∀ v, 0 < w v) (g : V → ℝ) (t c b : ℝ)
    (h : ∀ v, (g v - c)^2 ≤ b) :
    symKL (prob (tilt w g t)) (prob w) ≤ t^2 * b :=
  cost_bound hw g t b fun u _ => variance_le (tiltPositive hw g (u*t)) g c b h

section Source
variable [Fintype I] [Fintype K] [DecidableEq I] (B : Orbital V I)
    (G : Matrix K I ℝ) (δ : K → ℝ)

omit [Nonempty V] in
/-- The scalar variance in the integral is the quadratic form of G C Gᵀ. -/
theorem quadratic (a : V → ℝ) :
    cov a (B.expand (Gᵀ *ᵥ δ)) (B.expand (Gᵀ *ᵥ δ)) =
      δ ⬝ᵥ ((G * B.covariance a * Gᵀ) *ᵥ δ) := by
  rw [B.cov_bilinear, ← Matrix.mulVec_mulVec, ← Matrix.mulVec_mulVec,
    Matrix.dotProduct_mulVec, ← Matrix.mulVec_transpose]
  generalize Gᵀ *ᵥ δ = d
  simp only [Orbital.bilinear, Matrix.dotProduct, Matrix.mulVec, Finset.mul_sum]
  exact Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => by ring

/-- Any common operator bound along the closed segment suffices. -/
theorem source_cost [DecidableEq K] (hw : ∀ v, 0 < w v) (t L : ℝ)
    (h : ∀ u ∈ Set.Icc (0:ℝ) 1,
      ‖(G * B.covariance (path w (B.expand (Gᵀ *ᵥ δ)) t u) * Gᵀ).toEuclideanLin.toContinuousLinearMap‖ ≤ L) :
    symKL (prob (tilt w (B.expand (Gᵀ *ᵥ δ)) t)) (prob w) ≤
      t^2 * (‖(WithLp.equiv 2 _).symm δ‖^2 * L) := by
  apply cost_bound hw
  intro u hu
  rw [quadratic]
  let M := G * B.covariance (path w (B.expand (Gᵀ *ᵥ δ)) t u) * Gᵀ
  let x : Vec K := (WithLp.equiv 2 _).symm δ
  let F := M.toEuclideanLin.toContinuousLinearMap
  have e : ⟪x, F x⟫ = δ ⬝ᵥ (M *ᵥ δ) := by
    rw [EuclideanSpace.inner_eq_star_dotProduct, star_trivial]
    rfl
  refine e.symm.le.trans ((le_abs_self _).trans ((abs_real_inner_le_norm x (F x)).trans ?_))
  exact (mul_le_mul_of_nonneg_left ((F.le_opNorm x).trans
    (mul_le_mul_of_nonneg_right (h u hu) (norm_nonneg x))) (norm_nonneg x)).trans_eq
      (by change ‖x‖ * (L * ‖x‖) = ‖x‖^2 * L; ring)
end Source

section Risk
variable [Fintype X]
def risk (ν d loss : X → ℝ) := ∑ x, ν x * d x * loss x

/-- Negative loss difference, since the source tilt has a positive sign. -/
theorem risk_change (ν d d' : X → ℝ) (hν : ∀ x, 0 ≤ ν x) (loss : V → X → ℝ)
    (hw : ∀ v, 0 < w v) (t B : ℝ) (hB : ∀ v, ‖embed ν (loss v)‖ ≤ B) :
    symKL (prob (tilt w (fun v => risk ν d (loss v) - risk ν d' (loss v)) t)) (prob w)
      ≤ t^2 * (B^2 * ‖embed ν (d-d')‖^2) := by
  apply cost_uniform hw _ _ 0
  intro v
  have e : risk ν d (loss v) - risk ν d' (loss v) = ⟪embed ν (d-d'), embed ν (loss v)⟫ := by
    rw [embed_inner hν]
    simp [risk, mul_sub, sub_mul, Finset.sum_sub_distrib]
  rw [sub_zero, e, ← sq_abs, mul_comm (B^2), ← mul_pow]
  exact pow_le_pow_left₀ (abs_nonneg _) ((abs_real_inner_le_norm _ _).trans
    (mul_le_mul_of_nonneg_left (hB v) (norm_nonneg _))) _

omit [Fintype V] [Nonempty V] in
/-- Interpolating the input law changes the full risk, including the self-energy. -/
theorem risk_path (ν d d' : X → ℝ) (loss : V → X → ℝ) (ρ : V → ℝ) (t u : ℝ) :
    path (fun v => ρ v * Real.exp (-t * risk ν d (loss v)))
      (fun v => risk ν d (loss v) - risk ν d' (loss v)) t u =
    fun v => ρ v * Real.exp (-t * risk ν (fun x => (1-u)*d x + u*d' x) (loss v)) := by
  funext v
  have e : risk ν (fun x => (1-u)*d x + u*d' x) (loss v) =
      (1-u)*risk ν d (loss v) + u*risk ν d' (loss v) := by
    simp only [risk, Finset.mul_sum, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun _ _ => by ring
  simp only [path, tilt, e, mul_assoc, ← Real.exp_add]
  congr 2
  ring

end Risk
end MBL.Scale
