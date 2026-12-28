import MBL.Scale.Consequences

/-! Parts 2–5 and structure and scale. All expectations use the stated
law. The reference orbital weights enter only in computing coefficients. -/
noncomputable section
namespace MBL.Blog
open Scale
open scoped Matrix RealInnerProductSpace
variable {X V I K Y J N : Type} [Fintype X] [Fintype V] [Fintype K] [Fintype I]
  [DecidableEq K] [DecidableEq I] [Fintype Y] [DecidableEq J]
  (B : Orbital V I) (D : Orbital X K) (E : Orbital Y J)

omit [Fintype K] in
theorem moment_operator (P : X → ℝ) : gram D P = D.op (density D P) := by
  ext i j
  apply Finset.sum_congr rfl
  intro x _
  unfold density
  have := (D.pos x).ne'
  field_simp
  ring

omit [Fintype K] in
theorem covariance_gram (P : X → ℝ) (hp : mass P = 1) :
    D.covariance P = gram D P - Matrix.vecMulVec (moment D P) (moment D P) := by
  ext i j
  simp [Orbital.covariance, gram, moment, cov, avg, hp, Matrix.vecMulVec_apply, mul_assoc]

omit [Fintype I] in
theorem sample_table (g : V → X → ℝ) (x : N → X) (n : N) (i : I) :
    B.coef (fun v => g v (x n)) i = ∑ k, D.φ k (x n) * B.G D g k i := by
  simp only [Orbital.G, Matrix.of_apply, Orbital.coef, Finset.mul_sum]
  rw [Finset.sum_comm (f := fun k v => D.φ k (x n) * (B.μ v * B.φ i v * D.readout g k v))]
  apply Finset.sum_congr rfl
  intro v _
  conv_lhs => rw [← D.reconstruct (g v)]
  rw [Orbital.expand, Finset.mul_sum]
  unfold Orbital.readout
  exact Finset.sum_congr rfl fun _ _ => by ring

omit [Fintype K] in
theorem state_readout (s : V → X → Y) (γ : J) (i : K) :
    B.expand (B.T D E s γ i) = D.hidden E s γ i :=
  B.reconstruct _

omit [Fintype K] in
theorem output_readout (g : V → X → ℝ) (v : V) :
    B.G D g *ᵥ (fun a => B.φ a v) = D.coef (g v) :=
  funext fun i => congrFun (B.reconstruct (D.readout g i)) v

def loss (P f : X → ℝ) (A : ℝ → ℝ) (g : X → ℝ) :=
  ∑ x, P x * (A (g x) - f x * g x)

def weights (ρ : V → ℝ) (t : ℝ) (P f : X → ℝ) (A : ℝ → ℝ) (g : V → X → ℝ) :=
  fun v => ρ v * Real.exp (-t * loss P f A (g v))

theorem score_field (P f : X → ℝ) (g : V → X → ℝ) (v : V) :
    B.expand ((B.G D g)ᵀ *ᵥ gram D P *ᵥ D.coef f) v =
      ∑ x, P x * f x * g v x := by
  rw [field, output_readout, Matrix.dotProduct]
  simp_rw [source, D.reconstruct, Finset.sum_mul]
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro x _
  conv_rhs => rw [← D.reconstruct (g v)]
  rw [Orbital.expand, Finset.mul_sum]
  exact Finset.sum_congr rfl fun _ _ => by ring

theorem loss_modes (P f : X → ℝ) (A : ℝ → ℝ) (g : V → X → ℝ) (v : V) :
    loss P f A (g v) = (∑ x, P x * A (g v x)) -
      (gram D P *ᵥ D.coef f) ⬝ᵥ (B.G D g *ᵥ fun a => B.φ a v) := by
  rw [← field, score_field]
  simp only [loss, mul_sub, Finset.sum_sub_distrib, mul_assoc]

theorem empirical_loss [Fintype N] (x : N → X) (y : N → ℝ)
    (A : ℝ → ℝ) (g : V → X → ℝ) (v : V) :
    (∑ n, (A (g v (x n)) - y n * g v (x n))) / Fintype.card N =
      (∑ n, A (g v (x n))) / Fintype.card N -
      (fun k => (∑ n, y n * D.φ k (x n)) / Fintype.card N) ⬝ᵥ
        (B.G D g *ᵥ fun a => B.φ a v) := by
  rw [output_readout, Finset.sum_sub_distrib, sub_div]
  congr 1
  simp only [Matrix.dotProduct, div_mul_eq_mul_div, ← Finset.sum_div, Finset.sum_mul]
  rw [Finset.sum_comm]
  congr 1
  apply Finset.sum_congr rfl
  intro n _
  conv_lhs => rw [← D.reconstruct (g v)]
  rw [Orbital.expand, Finset.mul_sum]
  exact Finset.sum_congr rfl fun _ _ => by ring

theorem residual_gradient (P f g : X → ℝ) (A A' : ℝ → ℝ)
    (hA : ∀ x, HasDerivAt A (A' (g x)) (g x)) (j : K) :
    HasDerivAt (fun u => loss P f A (fun x => g x + u * D.φ j x))
      ((gram D P *ᵥ (D.coef (A' ∘ g) - D.coef f)) j) 0 := by
  rw [Matrix.mulVec_sub, Pi.sub_apply, source, source, D.reconstruct, D.reconstruct,
    ← Finset.sum_sub_distrib]
  apply HasDerivAt.sum
  intro x _
  have h : HasDerivAt (fun u => g x + u * D.φ j x) (D.φ j x) 0 := by
    simpa using ((hasDerivAt_id' (0:ℝ)).mul_const (D.φ j x)).const_add (g x)
  have a := hA x
  have ha : HasDerivAt A (A' (g x)) (g x + 0 * D.φ j x) := by simpa using a
  convert ((ha.comp 0 h).sub (h.const_mul (f x))).const_mul (P x) using 1
  simp only [Function.comp_apply]
  ring

omit [Fintype K] in
theorem weighted_hessian (P f g : X → ℝ) (A' A'' : ℝ → ℝ)
    (hA : ∀ x, HasDerivAt A' (A'' (g x)) (g x)) (i j : K) :
    HasDerivAt (fun u => ∑ x, P x * D.φ i x * (A' (g x + u * D.φ j x) - f x))
      (gram D (fun x => P x * A'' (g x)) i j) 0 := by
  apply HasDerivAt.sum
  intro x _
  have h : HasDerivAt (fun u => g x + u * D.φ j x) (D.φ j x) 0 := by
    simpa using ((hasDerivAt_id' (0:ℝ)).mul_const (D.φ j x)).const_add (g x)
  have ha : HasDerivAt A' (A'' (g x)) (g x + 0 * D.φ j x) := by simpa using hA x
  convert ((ha.comp 0 h).sub_const (f x)).const_mul (P x * D.φ i x) using 1
  ring

omit [Fintype V] in
theorem weight_change (ρ : V → ℝ) (t : ℝ) (P f d : X → ℝ) (A : ℝ → ℝ)
    (g : V → X → ℝ) (u : ℝ) :
    weights ρ t P (fun x => f x + u * d x) A g =
      tilt (weights ρ t P f A g) (fun v => ∑ x, P x * d x * g v x) (u*t) := by
  funext v
  simp only [weights, tilt, mul_assoc, ← Real.exp_add]
  congr 2
  simp only [loss, Finset.mul_sum, ← Finset.sum_add_distrib]
  exact Finset.sum_congr rfl fun _ _ => by ring

theorem state_rule_response [Nonempty V] (ρ : V → ℝ) (hρ : ∀ v, 0 < ρ v)
    (β : ℝ) (m : ℕ) (P f : X → ℝ) (A : ℝ → ℝ) (g : V → X → ℝ)
    (s : V → X → Y) (γ : J) (i j : K) :
    HasDerivAt (fun u => avg (weights ρ (β*m) P (fun x => f x + u * D.φ j x) A g)
      (D.hidden E s γ i))
      (β*m * ((B.T D E s γ * B.covariance (weights ρ (β*m) P f A g) *
        (B.G D g)ᵀ * gram D P) i j)) 0 := by
  simp_rw [weight_change]
  rw [← state_readout B]
  exact rule_response _ _ _ _ _ _ (massPositive (fun v => mul_pos (hρ v) (Real.exp_pos _))).ne' _ _ _

theorem field_iff [Nonempty V] (ρ : V → ℝ) (hρ : ∀ v, 0 < ρ v)
    {t : ℝ} (ht : t ≠ 0) (P f d : X → ℝ) (A : ℝ → ℝ) (g : V → X → ℝ) :
    prob (weights ρ t P (f+d) A g) = prob (weights ρ t P f A g) ↔
    ∀ i, i ≠ B.unit → ((B.G D g)ᵀ *ᵥ gram D P *ᵥ D.coef d) i = 0 := by
  have e := weight_change ρ t P f d A g 1
  simp only [one_mul, ← Pi.add_def] at e
  rw [e, ← funext (score_field B D P d g)]
  exact invisible B (fun v => mul_pos (hρ v) (Real.exp_pos _)) (Classical.arbitrary V) _ ht

omit [Fintype V] in
theorem weight_projection (ρ : V → ℝ) (t : ℝ) (P f : X → ℝ)
    (hp : ∀ x, 0 ≤ P x) (A : ℝ → ℝ) (g : V → X → ℝ) :
    weights ρ t P f A g = tilt (weights ρ t P 0 A g) (scores P g (embed P f)) t := by
  have e := weight_change ρ t P 0 f A g 1
  have h : scores P g (embed P f) = fun v => ∑ x, P x * f x * g v x :=
    funext fun v => embed_inner hp f (g v)
  rw [h]
  simpa only [Pi.zero_apply, zero_add, one_mul] using e

omit [Fintype K] in
/-- Part 5, Proposition 12. The source coordinate moves by u, not u/(βm). -/
theorem state_source_response (w : V → ℝ) (hw : mass w ≠ 0) (β : ℝ) (m : ℕ)
    (g : V → X → ℝ) (s : V → X → Y) (γ : J) (i j : K) :
    HasDerivAt (fun u => avg (tilt w (D.readout g j) (u*(β*m))) (D.hidden E s γ i))
      (β*m * ((B.T D E s γ * B.covariance w * (B.G D g)ᵀ) i j)) 0 := by
  have hd := B.susceptibility D E w hw g s γ i j
  have h := (hasDerivAt_id' (0:ℝ)).mul_const (β*m)
  rw [one_mul] at h
  rw [← zero_mul (β*m)] at hd
  rw [mul_comm (β*m)]
  exact hd.comp 0 h

omit [Fintype I] in
/-- Fixed-temperature conversion to the operator library's reference-based
weight. This changes with t when the reference differs from the prior. -/
theorem prior_adjustment (ρ : V → ℝ) (hρ : ∀ v, 0 < ρ v) (L : V → ℝ)
    {t : ℝ} (ht : t ≠ 0) :
    B.weight (fun v => L v - Real.log (ρ v / B.μ v) / t) t =
      fun v => ρ v * Real.exp (-t * L v) := by
  funext v
  rw [Orbital.weight, show -t * (L v - Real.log (ρ v / B.μ v) / t) =
    -t * L v + Real.log (ρ v / B.μ v) by field_simp; ring,
    Real.exp_add, Real.exp_log (div_pos (hρ v) (B.pos v))]
  have := (B.pos v).ne'
  field_simp
  ring

/-- Part 3 and Part 4 contractions. The two real observables can be
different entries, on different inputs, at different times. -/
theorem table_covariance {H : Type} (f : H → V → ℝ) (w : V → ℝ) :
    let G : Matrix H I ℝ := Matrix.of fun h => B.coef (f h)
    (Matrix.of fun a b => cov w (f a) (f b)) = G * B.covariance w * Gᵀ := by
  intro G
  ext i j
  rw [B.entry]
  exact B.push _ _ _

/-- The ordinary source coupling is minus the field in the Gibbs exponent. -/
theorem source_coupling (P f : X → ℝ) (g : V → X → ℝ) :
    B.coef (fun v => -∑ x, P x * f x * g v x) =
      -((B.G D g)ᵀ *ᵥ gram D P *ᵥ D.coef f) := by
  have e := B.recover ((B.G D g)ᵀ *ᵥ gram D P *ᵥ D.coef f)
  rw [funext (score_field B D P f g)] at e
  rw [← e]
  funext i
  simp [Orbital.coef, Finset.sum_neg_distrib]

end MBL.Blog
