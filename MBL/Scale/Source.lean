import MBL.FiniteResponse

/-! Propositions 1–3. The weights w include the prior and all terms fixed
along a perturbation. The input law P need not be the orbital reference. -/
noncomputable section
namespace MBL.Scale
open scoped Matrix
variable {V X I K H : Type} [Fintype V] [Fintype X] [Fintype I] [Fintype K]
  [DecidableEq I] [DecidableEq K]

def prob (w : V → ℝ) (v : V) := w v / mass w

theorem massPositive [Nonempty V] {w : V → ℝ} (hw : ∀ v, 0 < w v) : 0 < mass w :=
  Finset.sum_pos (fun v _ => hw v) Finset.univ_nonempty

omit [Fintype V] in
theorem tiltPositive {w : V → ℝ} (hw : ∀ v, 0 < w v) (g : V → ℝ) (t : ℝ) (v : V) :
    0 < tilt w g t v := mul_pos (hw v) (Real.exp_pos _)

theorem logRatio [Nonempty V] {w : V → ℝ} (hw : ∀ v, 0 < w v)
    (g : V → ℝ) (t : ℝ) (v : V) :
    Real.log (prob (tilt w g t) v / prob w v) =
      t * g v + (Real.log (mass w) - Real.log (mass (tilt w g t))) := by
  have h := tiltPositive hw g t
  have hm := massPositive hw
  have hn := massPositive h
  unfold prob
  rw [Real.log_div (div_pos (h v) hn).ne' (div_pos (hw v) hm).ne',
    Real.log_div (h v).ne' hn.ne', Real.log_div (hw v).ne' hm.ne']
  rw [tilt, Real.log_mul (hw v).ne' (Real.exp_pos _).ne', Real.log_exp]
  ring

/-- Posterior equality for a score increment is exactly constancy on the programs. -/
theorem unchanged {w : V → ℝ} (hw : ∀ v, 0 < w v) (v₀ : V) (g : V → ℝ)
    {t : ℝ} (ht : t ≠ 0) :
    prob (tilt w g t) = prob w ↔ ∀ v, g v = g v₀ := by
  letI : Nonempty V := ⟨v₀⟩
  constructor
  · intro e v
    have aux (u : V) := logRatio hw g t u
    have z (u : V) : prob w u ≠ 0 := (div_pos (hw u) (massPositive hw)).ne'
    simp only [e, div_self (z _), Real.log_one] at aux
    exact mul_left_cancel₀ ht (by linarith [aux v, aux v₀] : t * g v = t * g v₀)
  · intro h
    funext v
    simp only [prob, mass, tilt, h, ← Finset.sum_mul]
    exact mul_div_mul_right _ _ (Real.exp_pos _).ne'

variable (D : Orbital X K) (B : Orbital V I)

def moment (P : X → ℝ) (i : K) := ∑ x, P x * D.φ i x
def gram (P : X → ℝ) : Matrix K K ℝ :=
  Matrix.of fun i j => ∑ x, P x * D.φ i x * D.φ j x

theorem source (P : X → ℝ) (f : K → ℝ) (i : K) :
    (gram D P *ᵥ f) i = ∑ x, P x * D.φ i x * D.expand f x := by
  simp only [gram, Matrix.mulVec, Matrix.dotProduct, Matrix.of_apply, Orbital.expand,
    Finset.mul_sum, Finset.sum_mul]
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => by ring

/-- The score of a rule increment in program coordinates. -/
theorem field (G : Matrix K I ℝ) (P : X → ℝ) (f : K → ℝ) (v : V) :
    B.expand (Gᵀ *ᵥ gram D P *ᵥ f) v =
      (gram D P *ᵥ f) ⬝ᵥ (G *ᵥ fun a => B.φ a v) := by
  rw [Matrix.dotProduct_mulVec, Matrix.mulVec_transpose]
  rfl

/-- Each column is a genuine derivative along a change of one rule coefficient. -/
theorem response (G : Matrix K I ℝ) (T : Matrix H I ℝ)
    (P : X → ℝ) (w : V → ℝ) (hw : mass w ≠ 0) (t : ℝ) (i : H) (j : K) :
    HasDerivAt (fun u => avg (tilt w
      (B.expand ((Gᵀ * gram D P)ᵀ j)) (u * t)) (B.expand (T i)))
      (t * ((T * B.covariance w * Gᵀ * gram D P) i j)) 0 := by
  let L := (Gᵀ * gram D P)ᵀ
  have e : T * B.covariance w * Gᵀ * gram D P = T * B.covariance w * Lᵀ := by
    rw [Matrix.mul_assoc, show Lᵀ = Gᵀ * gram D P from Matrix.transpose_transpose _]
  rw [e, B.entry, ← B.cov_bilinear, mul_comm t]
  have hd := tilt_deriv w (B.expand (T i)) (B.expand (L j)) hw
  have h := (hasDerivAt_id' (0:ℝ)).mul_const t
  simp only [one_mul] at h
  rw [← zero_mul t] at hd
  exact hd.comp 0 h

theorem invisible {w : V → ℝ} (hw : ∀ v, 0 < w v) (v₀ : V) (h : I → ℝ)
    {t : ℝ} (ht : t ≠ 0) :
    prob (tilt w (B.expand h) t) = prob w ↔ ∀ a, a ≠ B.unit → h a = 0 := by
  rw [unchanged hw v₀ _ ht]
  constructor
  · intro hc a ha
    have e := congrFun (B.recover h) a
    rw [← e, Orbital.coef]
    simp_rw [hc, ← Finset.sum_mul]
    have z := B.orth a B.unit
    simp only [B.constant, mul_one, if_neg ha] at z
    rw [z, zero_mul]
  · intro hz v
    have e (u : V) : B.expand h u = h B.unit := by
      unfold Orbital.expand
      rw [Finset.sum_eq_single_of_mem B.unit (Finset.mem_univ _)
        (fun a _ ha => by rw [hz a ha, zero_mul]), B.constant, mul_one]
    rw [e, e]

theorem gram_tensor (P : X → ℝ) (i j : K) :
    gram D P i j = ∑ k, D.tensor i j k * moment D P k := by
  simp only [gram, Matrix.of_apply, moment, Finset.mul_sum]
  rw [Finset.sum_comm (f := fun k x => D.tensor i j k * (P x * D.φ k x))]
  apply Finset.sum_congr rfl
  intro x _
  rw [mul_assoc, D.multiply, Finset.mul_sum]
  exact Finset.sum_congr rfl fun _ _ => by ring

theorem sparse_source (P : X → ℝ) (f : K → ℝ) (i : K) :
    (gram D P *ᵥ f) i =
      ∑ j ∈ Finset.univ.filter (fun j => f j ≠ 0),
        ∑ k ∈ Finset.univ.filter (fun k => moment D P k ≠ 0),
          D.tensor i j k * moment D P k * f j := by
  simp only [Matrix.mulVec, Matrix.dotProduct, gram_tensor, Finset.sum_mul, Finset.sum_filter]
  apply Finset.sum_congr rfl
  intro j _
  by_cases h : f j = 0
  · simp [h]
  rw [if_pos h]
  apply Finset.sum_congr rfl
  intro k _
  by_cases e : moment D P k = 0 <;> simp [e]

theorem support (P : X → ℝ) (f : K → ℝ) (i : K) (h : (gram D P *ᵥ f) i ≠ 0) :
    ∃ j k, f j ≠ 0 ∧ moment D P k ≠ 0 ∧ D.tensor i j k ≠ 0 := by
  by_contra! hz
  apply h
  rw [sparse_source]
  refine Finset.sum_eq_zero fun j hj => Finset.sum_eq_zero fun k hk => ?_
  rw [hz j k (Finset.mem_filter.mp hj).2 (Finset.mem_filter.mp hk).2, zero_mul, zero_mul]

end MBL.Scale
