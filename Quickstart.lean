import MBL.Atomic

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
