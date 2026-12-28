import MBL.Scale.Source

/-! Propositions 4 and 5, one group element at a time. -/
noncomputable section
namespace MBL.Scale
open Matrix
variable {X V I K H : Type} [Fintype X] [Fintype V] [Fintype K] [Fintype I]
  [DecidableEq K] [DecidableEq I] [Fintype H]

theorem reindex (e : Equiv.Perm X) {P : X → ℝ} (hp : ∀ x, P (e x) = P x)
    (f : X → ℝ) : ∑ x, P x * f (e x) = ∑ x, P x * f x := by
  simpa only [hp] using Equiv.sum_comp e (fun x => P x * f x)

theorem data_symmetry (D : Orbital X K) (e : Equiv.Perm X) {P : X → ℝ}
    (hp : ∀ x, P (e x) = P x) (R : Matrix K K ℝ) (ho : Rᵀ * R = 1)
    (he : ∀ x i, D.expand (R i) x = D.φ i (e x)) :
    R *ᵥ moment D P = moment D P ∧ R * gram D P * Rᵀ = gram D P ∧
    gram D P * R = R * gram D P := by
  have conj : R * gram D P * Rᵀ = gram D P := by
    ext i j
    have h := reindex e hp (fun x => D.φ i x * D.φ j x)
    simp only [← he] at h
    simp only [gram, of_apply, ← mul_assoc (P _) (D.φ i _) (D.φ j _)] at *
    refine Eq.trans ?_ h
    simp only [mul_apply, of_apply, transpose_apply, Orbital.expand, Finset.mul_sum, Finset.sum_mul]
    conv_rhs => rw [Finset.sum_comm]
    apply Finset.sum_congr rfl
    intro b _
    rw [Finset.sum_comm]
    apply Finset.sum_congr rfl
    intro x _
    apply Finset.sum_congr rfl
    intro a _
    ring
  refine ⟨?_, conj, ?_⟩
  · funext i
    refine Eq.trans ?_ (reindex e hp (D.φ i))
    simp only [← he, mulVec, dotProduct, moment, Orbital.expand, Finset.mul_sum]
    rw [Finset.sum_comm]
    exact Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => by ring
  · calc
      _ = R * gram D P * Rᵀ * R := by rw [conj]
      _ = _ := by rw [Matrix.mul_assoc, ho, Matrix.mul_one]

theorem cov_symmetry (B : Orbital V I) (e : Equiv.Perm V) {w : V → ℝ}
    (hw : ∀ v, w (e v) = w v) (Q : Matrix I I ℝ) (ho : Qᵀ * Q = 1)
    (he : ∀ v i, B.expand (Q i) v = B.φ i (e v)) :
    Q * B.covariance w = B.covariance w * Q := by
  have h : Q * B.covariance w * Qᵀ = B.covariance w := by
    ext i j
    rw [B.entry, ← B.cov_bilinear]
    change _ = cov w (B.φ i) (B.φ j)
    rw [show B.expand (Q i) = fun v => B.φ i (e v) from funext (fun v => he v i),
      show B.expand (Q j) = fun v => B.φ j (e v) from funext (fun v => he v j)]
    unfold cov avg
    rw [reindex e hw (fun v => B.φ i v * B.φ j v), reindex e hw (B.φ i), reindex e hw (B.φ j)]
  calc
    _ = Q * B.covariance w * Qᵀ * Q := by rw [Matrix.mul_assoc, ho, Matrix.mul_one]
    _ = _ := by rw [h]

theorem orthogonal_dot (R : Matrix K K ℝ) (ho : Rᵀ * R = 1) (x y : K → ℝ) :
    (R *ᵥ x) ⬝ᵥ (R *ᵥ y) = x ⬝ᵥ y := by
  rw [dotProduct_mulVec, ← mulVec_transpose, mulVec_mulVec, ho, one_mulVec]

omit [Fintype V] in
theorem posterior_symmetry (e : Equiv.Perm X) (d : Equiv.Perm V) {P : X → ℝ}
    (hp : ∀ x, P (e x) = P x) (ρ : V → ℝ) (hρ : ∀ v, ρ (d v) = ρ v)
    (R : Matrix K K ℝ) (ho : Rᵀ * R = 1) (s : K → ℝ) (hs : R *ᵥ s = s)
    (ψ : X → K → ℝ) (c : V → K → ℝ)
    (hx : ∀ x, ψ (e x) = R *ᵥ ψ x) (hc : ∀ v, c (d v) = R *ᵥ c v)
    (A : ℝ → ℝ) (t : ℝ) (v : V) :
    let w := fun u => ρ u * Real.exp (t * (s ⬝ᵥ c u - ∑ x, P x * A (ψ x ⬝ᵥ c u)))
    w (d v) = w v := by
  intro w
  have z := reindex e hp (fun x => A (ψ x ⬝ᵥ c (d v)))
  simp only [hx, hc, orthogonal_dot R ho] at z
  have h := orthogonal_dot R ho s (c v)
  rw [hs] at h
  simp only [w, hρ, hc, h, ← z]

theorem response_symmetry (T : Matrix H I ℝ) (G : Matrix K I ℝ)
    (U : Matrix H H ℝ) (R M : Matrix K K ℝ) (Q C : Matrix I I ℝ)
    (hq : Q * Qᵀ = 1) (hr : Rᵀ * R = 1)
    (hg : G * Q = R * G) (ht : T * Q = U * T)
    (hm : M * R = R * M) (hc : Q * C = C * Q) (t : ℝ) :
    U * (t • (T * C * Gᵀ * M)) = (t • (T * C * Gᵀ * M)) * R := by
  have h : Q * Gᵀ = Gᵀ * R := by
    have e := congrArg Matrix.transpose hg
    rw [transpose_mul, transpose_mul] at e
    calc
      _ = Q * (Gᵀ * Rᵀ) * R := by rw [Matrix.mul_assoc, Matrix.mul_assoc, hr, Matrix.mul_one]
      _ = _ := by rw [← e, ← Matrix.mul_assoc, hq, Matrix.one_mul]
  rw [Matrix.mul_smul, Matrix.smul_mul, ← Matrix.mul_assoc, ← Matrix.mul_assoc,
    ← Matrix.mul_assoc, ← ht, Matrix.mul_assoc T Q, hc, ← Matrix.mul_assoc,
    Matrix.mul_assoc _ Q, h, Matrix.mul_assoc _ _ M, Matrix.mul_assoc Gᵀ, ← hm]
  simp only [Matrix.mul_assoc]

/-- The vanishing-block argument in arbitrary real representations.
Irreducibility is stated as the invariant-subspace test. -/
theorem forbidden_block {E F G : Type} [AddCommGroup E] [Module ℝ E]
    [AddCommGroup F] [Module ℝ F] (r : G → Module.End ℝ E) (s : G → Module.End ℝ F)
    (ir : ∀ W : Submodule ℝ E, (∀ g x, x ∈ W → r g x ∈ W) → W = ⊥ ∨ W = ⊤)
    (is : ∀ W : Submodule ℝ F, (∀ g x, x ∈ W → s g x ∈ W) → W = ⊥ ∨ W = ⊤)
    (hne : ¬ ∃ e : E ≃ₗ[ℝ] F, ∀ g x, e (r g x) = s g (e x))
    (L : E →ₗ[ℝ] F) (h : ∀ g x, L (r g x) = s g (L x)) : L = 0 := by
  rcases ir (LinearMap.ker L) (by
    intro g x hx
    rw [LinearMap.mem_ker] at *
    rw [h, hx, map_zero]) with hk | hk
  · rcases is (LinearMap.range L) (by
      rintro g _ ⟨x,rfl⟩
      exact ⟨r g x,h g x⟩) with hi | hi
    · exact LinearMap.range_eq_bot.mp hi
    · exact False.elim (hne ⟨LinearEquiv.ofBijective L
        ⟨LinearMap.ker_eq_bot.mp hk, LinearMap.range_eq_top.mp hi⟩,h⟩)
  · exact LinearMap.ker_eq_top.mp hk

end MBL.Scale
