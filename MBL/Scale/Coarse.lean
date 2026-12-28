import MBL.Scale.Cost

/-! Proposition 16. Weighted vectors quotient out null inputs automatically.
Projection onto observable P Z is conditional expectation given Z. -/
noncomputable section
namespace MBL.Scale
open scoped RealInnerProductSpace
variable {X V Z : Type} [Fintype X] [Fintype V]

def residual (S : Space X) (x : Vec X) := x - (orthogonalProjection S x : Vec X)

theorem residual_inner (S : Space X) (x y : Vec X) :
    ⟪residual S x, residual S y⟫ = ⟪residual S x, y⟫ := by
  unfold residual
  rw [inner_sub_right, orthogonalProjection_inner_eq_zero _ _ (orthogonalProjection S y).property,
    sub_zero]

theorem embed_sub (P f g : X → ℝ) :
    embed P (f-g) = embed P f - embed P g := by
  apply PiLp.ext
  intro x
  change √(P x) * (f x - g x) = √(P x) * f x - √(P x) * g x
  ring

def scores (P : X → ℝ) (g : V → X → ℝ) (f : Vec X) (v : V) :=
  ⟪f, embed P (g v)⟫

omit [Fintype V] in
theorem score_diff (P : X → ℝ) (g : V → X → ℝ) (x y : Vec X) (v v₀ : V) :
    (scores P g x v - scores P g y v) - (scores P g x v₀ - scores P g y v₀) =
      ⟪x-y, embed P (g v - g v₀)⟫ := by
  rw [embed_sub, inner_sub_right, inner_sub_left, inner_sub_left]
  rfl

/-- A fixed base weight includes the self-energy and prior. -/
theorem same_task {w : V → ℝ} (hw : ∀ v, 0 < w v) (P : X → ℝ) (g : V → X → ℝ)
    (v₀ : V) {t : ℝ} (ht : t ≠ 0) (x y : Vec X) :
    prob (tilt w (scores P g x) t) = prob (tilt w (scores P g y) t) ↔
      ∀ v, ⟪x-y, embed P (g v - g v₀)⟫ = 0 := by
  have e : tilt w (scores P g x) t =
      tilt (tilt w (scores P g y) t) (scores P g x - scores P g y) t := by
    funext v
    simp only [tilt, Pi.sub_apply, mul_assoc, ← Real.exp_add]
    congr 2
    ring
  rw [e, unchanged (tiltPositive hw _ _) v₀ _ ht]
  simp only [Pi.sub_apply, ← score_diff, sub_eq_zero]

theorem coarse_iff {w : V → ℝ} (hw : ∀ v, 0 < w v) (P : X → ℝ) (g : V → X → ℝ)
    (v₀ : V) {t : ℝ} (ht : t ≠ 0) (q : X → Z) :
    (∀ f : X → ℝ, prob (tilt w (scores P g (embed P f)) t) =
      prob (tilt w (scores P g (orthogonalProjection (observable P q) (embed P f))) t)) ↔
    ∀ v, embed P (g v - g v₀) ∈ observable P q := by
  simp only [same_task hw P g v₀ ht]
  constructor
  · intro h v
    let d := embed P (g v - g v₀)
    have e : ⟪residual (observable P q) d, d⟫ = 0 := h (g v - g v₀) v
    rw [← residual_inner, real_inner_self_eq_norm_sq, sq_eq_zero_iff, norm_eq_zero] at e
    exact orthogonalProjection_eq_self_iff.mp (sub_eq_zero.mp e).symm
  · exact fun h f v => orthogonalProjection_inner_eq_zero _ _ (h v)

theorem coarse_cost [Nonempty V] {w : V → ℝ} (hw : ∀ v, 0 < w v)
    (P : X → ℝ) (g : V → X → ℝ) (v₀ : V) (t : ℝ) (q : X → Z) (x : Vec X)
    (L : ℝ) (hL : ∀ v, ‖residual (observable P q) (embed P (g v - g v₀))‖^2 ≤ L) :
    let S := observable P q
    let p := orthogonalProjection S x
    symKL (prob (tilt w (scores P g x) t)) (prob (tilt w (scores P g p) t))
      ≤ t^2 * (‖residual S x‖^2 * L) := by
  intro S p
  let d := scores P g x - scores P g p
  have e : tilt w (scores P g x) t = tilt (tilt w (scores P g p) t) d t := by
    funext v
    simp only [d, tilt, Pi.sub_apply, mul_assoc, ← Real.exp_add]
    congr 2
    ring
  rw [e]
  apply cost_uniform (tiltPositive hw _ _) _ _ (d v₀)
  intro v
  have a : d v - d v₀ = ⟪residual S x, residual S (embed P (g v - g v₀))⟫ := by
    rw [residual_inner]
    exact score_diff P g x p v v₀
  rw [a, ← sq_abs]
  refine (pow_le_pow_left₀ (abs_nonneg _) (abs_real_inner_le_norm _ _) 2).trans ?_
  rw [mul_pow]
  exact mul_le_mul_of_nonneg_left (hL v) (sq_nonneg _)

/-- Refining observations supplies orthogonal increments. -/
theorem hierarchy (S : ℕ → Space X) (h : ∀ j, S j ≤ S (j+1)) (x : Vec X) (n : ℕ)
    (hx : x ∈ S n) :
    let y := fun j => (orthogonalProjection (S j) x : Vec X)
    x = y 0 + ∑ j ∈ Finset.range n, (y (j+1) - y j) ∧
    ‖x‖^2 = ‖y 0‖^2 + ∑ j ∈ Finset.range n, ‖y (j+1) - y j‖^2 := by
  intro y
  have e (j : ℕ) : ‖y (j+1) - y j‖^2 = ‖y (j+1)‖^2 - ‖y j‖^2 := by
    have hp := norm_sq_eq_add_norm_sq_projection (y (j+1)) (S j)
    rw [← Submodule.norm_coe (orthogonalProjection (S j)ᗮ _),
        orthogonalProjection_orthogonal_val] at hp
    unfold y at *
    rw [orthogonalProjection_orthogonalProjection_of_le (h j)] at hp
    simp only [Submodule.norm_coe] at *
    linarith
  have hy : y n = x := orthogonalProjection_eq_self_iff.mpr hx
  simp_rw [e, Finset.sum_range_sub, hy]
  constructor
  · abel
  · rw [Finset.sum_range_sub (fun j => ‖y j‖^2), hy]
    abel

/-- The span used by observable consists exactly of functions of q,
in weighted coordinates. Null inputs impose no condition. -/
theorem observable_iff (P : X → ℝ) (q : X → Z) (x : Vec X) :
    x ∈ observable P q ↔ ∃ f : Z → ℝ, embed P (f ∘ q) = x := by
  constructor
  · intro h
    induction h using Submodule.span_induction with
    | mem y hy => exact hy
    | zero =>
      refine ⟨0, ?_⟩
      apply PiLp.ext
      intro i
      exact mul_zero _
    | add a b _ _ ha hb =>
      obtain ⟨f,rfl⟩ := ha
      obtain ⟨g,rfl⟩ := hb
      refine ⟨f+g, ?_⟩
      apply PiLp.ext
      exact fun i => mul_add (√(P i)) (f (q i)) (g (q i))
    | smul a b _ hb =>
      obtain ⟨f,rfl⟩ := hb
      refine ⟨a • f, ?_⟩
      apply PiLp.ext
      exact fun i => mul_left_comm (√(P i)) a (f (q i))
  · rintro ⟨f,rfl⟩
    exact obs_mem _ _ _

theorem coarse_risk [Fintype Z] [DecidableEq Z] (P : X → ℝ) (hp : ∀ x, 0 ≤ P x)
    (q : X → Z) (f : X → ℝ) (g m : Z → ℝ) (A : ℝ → ℝ)
    (hm : (orthogonalProjection (observable P q) (embed P f) : Vec X) = embed P (m ∘ q)) :
    ∑ x, P x * (A (g (q x)) - f x * g (q x)) =
    ∑ z, (∑ x ∈ Finset.univ.filter (fun x => q x = z), P x) * (A (g z) - m z * g z) := by
  have h := orthogonalProjection_inner_eq_zero (K := observable P q) (embed P f)
    _ (obs_mem P q g)
  rw [hm, inner_sub_left, embed_inner hp, embed_inner hp, sub_eq_zero] at h
  have aux : ∑ z, (∑ x ∈ Finset.univ.filter (fun x => q x = z), P x) * (A (g z) - m z * g z) =
      ∑ x, P x * (A (g (q x)) - m (q x) * g (q x)) := by
    rw [← Finset.sum_fiberwise Finset.univ q (fun x => P x * (A (g (q x)) - m (q x) * g (q x)))]
    apply Finset.sum_congr rfl
    intro z _
    rw [Finset.sum_mul]
    exact Finset.sum_congr rfl fun x hx => by rw [(Finset.mem_filter.mp hx).2]
  rw [aux]
  simp only [Function.comp_apply, mul_sub, Finset.sum_sub_distrib, mul_assoc] at *
  rw [h]

end MBL.Scale
