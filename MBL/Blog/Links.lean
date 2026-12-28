import MBL.Blog.Tables
import MBL.Blog.Products
import MBL.Scale

/-! Specializations of structure and scale to the blog's program output,
state modes, and physical change of task. -/
noncomputable section
namespace MBL.Blog
open Scale Matrix Finset
variable {X V I K Y J : Type} [Fintype X] [Fintype V] [Fintype K] [Fintype I]
  [DecidableEq K] [DecidableEq I] [Fintype Y] [DecidableEq J]
  (B : Orbital V I) (D : Orbital X K) (E : Orbital Y J)

theorem symmetric_response (e : Equiv.Perm X) (d : Equiv.Perm V)
    (ρ : V → ℝ) (hρ : ∀ v, ρ (d v) = ρ v) (t : ℝ)
    (P f : X → ℝ) (hp : ∀ x, P (e x) = P x) (A : ℝ → ℝ) (g : V → X → ℝ)
    (S : V → X → Y) (γ : J) (R U : Matrix K K ℝ) (Q : Matrix I I ℝ)
    (hr : Rᵀ * R = 1) (hq : Qᵀ * Q = 1)
    (hx : ∀ x i, D.expand (R i) x = D.φ i (e x))
    (hv : ∀ v i, B.expand (Q i) v = B.φ i (d v))
    (hg : B.G D g * Q = R * B.G D g) (hT : B.T D E S γ * Q = U * B.T D E S γ)
    (hs : R *ᵥ gram D P *ᵥ D.coef f = gram D P *ᵥ D.coef f) :
    let Jρ := t • (B.T D E S γ * B.covariance (weights ρ t P f A g) * (B.G D g)ᵀ * gram D P)
    U * Jρ = Jρ * R := by
  let ψ := fun x k => D.φ k x
  let c := fun v => D.coef (g v)
  have hc (v : V) : c (d v) = R *ᵥ c v := by
    unfold c
    rw [← output_readout B D g, ← output_readout B D g v]
    have he : (fun a => B.φ a (d v)) = Q *ᵥ (fun a => B.φ a v) :=
      funext fun i => (hv v i).symm
    rw [he, mulVec_mulVec, hg, mulVec_mulVec]
  have hψ (x : X) : ψ (e x) = R *ᵥ ψ x := funext fun i => (hx x i).symm
  have hw : weights ρ t P f A g =
      fun v => ρ v * Real.exp (t * ((gram D P *ᵥ D.coef f) ⬝ᵥ c v -
        ∑ x, P x * A (ψ x ⬝ᵥ c v))) := by
    funext v
    have out (x : X) : ψ x ⬝ᵥ c v = g v x := by
      rw [dotProduct_comm]
      exact congrFun (D.reconstruct (g v)) x
    simp only [weights, loss_modes B D, output_readout, out, neg_mul, ← mul_neg, neg_sub, c]
  have inv (v : V) : weights ρ t P f A g (d v) = weights ρ t P f A g v := by
    rw [hw]
    exact posterior_symmetry e d hp ρ hρ R hr _ hs ψ c hψ hc A t v
  exact response_symmetry _ _ _ _ _ _ _ ((Matrix.mul_eq_one_comm).mp hq) hr hg hT
    (data_symmetry D e hp R hr hx).2.2 (cov_symmetry B d inv Q hq hv) t

theorem centered_response [Nonempty V] (ρ : V → ℝ) (hρ : ∀ v, 0 < ρ v)
    (t : ℝ) (P f : X → ℝ) (hp : mass P = 1) (A : ℝ → ℝ) (g : V → X → ℝ)
    (s : V → X → Y) (γ : J) (i j : K) :
    HasDerivAt (fun u => avg (weights ρ t P (fun x => f x + u * (D.φ j x - moment D P j)) A g)
      (D.hidden E s γ i))
      (t * ((B.T D E s γ * B.covariance (weights ρ t P f A g) *
        (B.G D g)ᵀ * D.covariance P) i j)) 0 := by
  let w := weights ρ t P f A g
  let M := D.covariance P
  let L := ((B.G D g)ᵀ * M)ᵀ
  have col : (fun v => ∑ x, P x * (D.φ j x - moment D P j) * g v x) = B.expand (L j) := by
    funext v
    let a := fun k => M k j
    have e : L j = (B.G D g)ᵀ *ᵥ a := rfl
    rw [e]
    change _ = ((B.G D g)ᵀ *ᵥ a) ⬝ᵥ (fun k => B.φ k v)
    rw [mulVec_transpose, ← dotProduct_mulVec, output_readout]
    have aux (k : K) : a k = ∑ x, P x * D.φ k x * (D.φ j x - moment D P j) := by
      unfold a M
      rw [covariance_gram D P hp]
      simp only [Matrix.sub_apply, vecMulVec_apply, gram, of_apply, moment, mul_sub,
        sum_sub_distrib, ← sum_mul]
    simp only [dotProduct,aux,Finset.sum_mul]
    rw [sum_comm]
    apply sum_congr rfl
    intro x _
    conv_lhs => rw [← D.reconstruct (g v)]
    rw [Orbital.expand, Finset.mul_sum]
    exact sum_congr rfl fun _ _ => by ring
  have hm : mass w ≠ 0 :=
    (massPositive (fun v => mul_pos (hρ v) (Real.exp_pos _ : 0 < Real.exp (-t * loss P f A (g v))))).ne'
  have hd := tilt_deriv w (B.expand (B.T D E s γ i)) (B.expand (L j)) hm
  rw [B.cov_bilinear, ← B.entry w (B.T D E s γ) L i j, state_readout] at hd
  simp_rw [weight_change]
  rw [col, Matrix.mul_assoc _ (B.G D g)ᵀ, mul_comm t]
  have h := (hasDerivAt_id' (0:ℝ)).mul_const t
  rw [one_mul] at h
  rw [← zero_mul t] at hd
  exact hd.comp 0 h

theorem task_cost [Nonempty V] (ρ : V → ℝ) (hρ : ∀ v, 0 < ρ v)
    (t : ℝ) (P f d : X → ℝ) (A : ℝ → ℝ) (g : V → X → ℝ) :
    let δ := gram D P *ᵥ D.coef d
    let w := fun u => weights ρ t P (fun x => f x + u * d x) A g
    symKL (prob (weights ρ t P (f+d) A g)) (prob (weights ρ t P f A g)) =
    t^2 * ∫ u in (0:ℝ)..1, δ ⬝ᵥ ((B.G D g * B.covariance (w u) * (B.G D g)ᵀ) *ᵥ δ) := by
  intro δ w
  have hw (v : V) : 0 < weights ρ t P f A g v := mul_pos (hρ v) (Real.exp_pos _)
  have h := weight_change ρ t P f d A g 1
  simp only [one_mul, ← Pi.add_def] at h
  rw [h, ← funext (score_field B D P d g), cost_integral hw]
  unfold w δ
  simp_rw [weight_change, ← funext (score_field B D P d g), path, quadratic]

section Sites
variable {H : Type} [Fintype H] [DecidableEq H] [MetricSpace H] {A L : H → Type}
  [∀ i, Fintype (A i)] [∀ i, Fintype (L i)] [∀ i, DecidableEq (L i)]
  (R : ∀ i, Orbital (A i) (L i))

def diameterBin (a : ∀ i, L i) := Nat.log 2 ⌊Metric.diam (active R a : Set H)⌋₊

theorem atomic_shells (P : (∀ i, A i) → ℝ) (hp : ∑ x, P x = 1) :
    let O := Orbital.product R
    let S := univ.erase O.unit
    let high := S.filter (fun a => 2 ≤ Orbital.interactionOrder R a)
    let bin := fun a => (Orbital.interactionOrder R a, diameterBin R a)
    ‖embed O.μ (density O P - 1)‖^2 =
      (∑ a ∈ S.filter (fun a => Orbital.interactionOrder R a = 1), (moment O P a)^2) +
        ∑ b ∈ high.image bin, shell O P high bin b := by
  intro O S high bin
  have h : high = S.filter (fun a => Orbital.interactionOrder R a ≠ 1) := by
    apply filter_congr
    intro a ha
    exact ⟨fun h => by omega, higher_order R a (mem_erase.mp ha).1⟩
  rw [h]
  exact order_scale O P hp _ _
end Sites
end MBL.Blog
