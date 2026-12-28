import MBL.Atomic
import MBL.Blog.Tables
import MBL.FiniteExamples

/-! Working from coefficients J on any finite product.
Try changing the index set or reference probabilities independently by site. -/
noncomputable section
open MBL
namespace Quickstart
variable {D : Type} [Fintype D] [DecidableEq D] {A : D → Type}
  [∀ i, Fintype (A i)] [∀ i, DecidableEq (A i)]
  (μ : ∀ i, A i → ℝ) (o : ∀ i, A i)
  (hp : ∀ i x, 0 < μ i x) (hn : ∀ i, ∑ x, μ i x = 1)

def basis : Orbital (∀ i, A i) (∀ i, A i) :=
  Orbital.product (fun i => Orbital.ofProbability (μ i) (o i) (hp i) (hn i))

section
variable {X I : Type} [Fintype X] [Fintype I] [DecidableEq I] (B : Orbital X I)
  (J : I → ℝ) (t : ℝ)

-- The exponential can be evaluated from the contracted tensor.
example (a b : I) :
    NormedSpace.exp ℝ ((-t) • B.hamiltonian J) a b =
      ∑ x, B.μ x * B.φ a x * B.φ b x * Real.exp (-t * B.expand J x) := by
  rw [← B.Q_tensor, B.Q_entry]

-- The zeroth coordinate is a label and need not be the number zero.
example (a : I) (k : ℕ) :
    iteratedDeriv k (fun u => B.R (B.expand J) u a) 0 =
      (-1:ℝ)^k * ((B.hamiltonian J)^k) a B.unit := by
  rw [B.assembled, B.R_at_zero]

-- This graph is computed from the tensor and couplings alone.
example (a b : I) (k : ℕ) (hd : ¬Within (B.hamiltonian J) k a b) :
    iteratedDeriv k (fun u => B.covariance (B.weight (B.expand J) u) a b) 0 = 0 := by
  rw [B.assembled] at hd
  exact B.covariance_distance _ hd

-- The complete covariance can be recovered from a single exponential.
example :
    let Q := NormedSpace.exp ℝ ((-t) • B.hamiltonian J)
    let z := Q B.unit B.unit
    B.covariance (B.weight (B.expand J) t) =
      z⁻¹ • Q - (z^2)⁻¹ • (Q * Orbital.projector B.unit * Q) := by
  rw [← B.Q_tensor]
  dsimp only
  rw [B.Q_partition, B.covariance_matrix]
end
end Quickstart

namespace Quickstart
open MBL.AtomicExamples MBL.Blog MBL.Scale
open scoped Matrix

/- A nonuniform three-state atom in all three roles. Only input 2 occurs,
where φ₁ = 2. With gᵥ(x) = φ₁(v)φ₁(x), changing the rule by u φ₁
tilts by 4u φ₁(v) before multiplying by βm = 6. The slope must be 24. -/
private def actual (x : Fin 3) : ℝ := if x = 2 then 1 else 0
private def logit (v x : Fin 3) := tri.φ 1 v * tri.φ 1 x
private def state (v _ : Fin 3) := v

example : HasDerivAt (fun u => avg
    (weights tri.μ (2*3) actual (fun x => u * tri.φ 1 x) (fun _ => 0) logit)
    (tri.φ 1)) 24 0 := by
  have h := state_rule_response tri tri tri tri.μ tri.pos 2 3 actual 0
    (fun _ => 0) logit state 1 tri.unit 1
  have e : tri.hidden tri state 1 tri.unit = tri.φ 1 := by
    funext v
    simp [Orbital.hidden, Orbital.coef, state, tri.constant, ← Finset.sum_mul, tri.normalized]
  have w : weights tri.μ (2*3) actual 0 (fun _ => 0) logit = tri.μ := by
    funext v
    simp [weights, loss]
  have c : (fun v => ∑ x, actual x * tri.φ 1 x * logit v x) =
      fun v => 4 * tri.φ 1 v := by
    funext v
    simp [actual,logit,tri,phi,Fin.sum_univ_succ]
    ring
  norm_num only [Nat.cast_ofNat, Pi.zero_apply, zero_add, e] at h
  norm_num at w ⊢
  let L := ((tri.G tri logit)ᵀ * gram tri actual)ᵀ
  have hc : cov tri.μ (tri.φ 1) (fun v => 4 * tri.φ 1 v) = 4 := by
    norm_num [cov, avg, mass, tri, phi, AtomicExamples.prob, Fin.sum_univ_succ]
  rw [Matrix.mul_assoc _ (tri.G tri logit)ᵀ,
    show (tri.G tri logit)ᵀ * gram tri actual = Lᵀ from rfl,
    tri.entry, ← tri.cov_bilinear, state_readout, e, funext (score_column tri tri actual logit · 1),
    c, w, hc] at h
  norm_num at h
  exact h
end Quickstart
