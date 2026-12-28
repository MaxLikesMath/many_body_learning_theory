import MBL.Scale.Source

/-! Proposition 8. Row budgets can be chosen to be the exact row maxima,
or uniform upper bounds for an entire family of finite systems. -/
noncomputable section
namespace MBL.Scale
open Matrix
variable {X I K H Y : Type} [Fintype X] [Fintype I] [Fintype K]

theorem centered_source [DecidableEq K] (D : Orbital X K) (P : X → ℝ)
    (hp : mass P = 1) (u : K → ℝ) (i : K) :
    (D.covariance P *ᵥ u) i = ∑ x, P x * D.φ i x * (D.expand u x - (moment D P ⬝ᵥ u)) := by
  simp only [mulVec, dotProduct, Orbital.covariance, of_apply, cov, avg, hp, div_one,
    Orbital.expand, moment, sub_mul, mul_sub, Finset.sum_sub_distrib]
  congr 1
  · simp only [Finset.sum_mul, Finset.mul_sum]
    rw [Finset.sum_comm]
    exact Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => by ring
  · rw [← Finset.sum_mul]
    simp only [mul_assoc, ← Finset.mul_sum]

variable [PseudoMetricSpace Y]

def Rows (a : ℝ) (x : H → Y) (y : I → Y) (A : Matrix H I ℝ) (b : ℝ) :=
  ∀ i, ∑ j, |A i j| * Real.exp (a * dist (x i) (y j)) ≤ b

theorem Rows.mul {a b c : ℝ} (ha : 0 ≤ a) (hc : 0 ≤ c)
    {x : H → Y} {y : I → Y} {z : K → Y} {A : Matrix H I ℝ} {B : Matrix I K ℝ}
    (hA : Rows a x y A b) (hB : Rows a y z B c) : Rows a x z (A * B) (b*c) := by
  intro i
  calc
    _ ≤ ∑ j, ∑ k, (|A i k| * Real.exp (a * dist (x i) (y k))) *
        (|B k j| * Real.exp (a * dist (y k) (z j))) := by
      apply Finset.sum_le_sum
      intro j _
      rw [mul_apply]
      refine (mul_le_mul_of_nonneg_right (Finset.abs_sum_le_sum_abs _ _)
        (Real.exp_pos _).le).trans ?_
      rw [Finset.sum_mul]
      apply Finset.sum_le_sum
      intro k _
      have e := Real.exp_le_exp.mpr (mul_le_mul_of_nonneg_left
        (dist_triangle (x i) (y k) (z j)) ha)
      rw [mul_add, Real.exp_add] at e
      rw [abs_mul]
      exact (mul_le_mul_of_nonneg_left e (by positivity : 0 ≤ |A i k| * |B k j|)).trans_eq
        (by ring)
    _ ≤ b*c := by
      rw [Finset.sum_comm]
      refine le_trans ?_ (mul_le_mul_of_nonneg_right (hA i) hc)
      rw [Finset.sum_mul]
      apply Finset.sum_le_sum
      intro k _
      rw [← Finset.mul_sum]
      exact mul_le_mul_of_nonneg_left (hB k) (by positivity)

theorem locality {a b c g k t : ℝ} (ha : 0 ≤ a) (ht : 0 ≤ t)
    (hc : 0 ≤ c) (hg : 0 ≤ g) (hk : 0 ≤ k)
    {s : H → Y} {p : I → Y} {x : K → Y}
    {T : Matrix H I ℝ} {C : Matrix I I ℝ} {G : Matrix I K ℝ} {K' : Matrix K K ℝ}
    (hT : Rows a s p T b) (hC : Rows a p p C c)
    (hG : Rows a p x G g) (hK : Rows a x x K' k) (i : H) (j : K) :
    |t * (T * C * G * K') i j| ≤ t * b * c * g * k * Real.exp (-a * dist (s i) (x j)) := by
  have h := Rows.mul ha hk (Rows.mul ha hg (Rows.mul ha hc hT hC) hG) hK i
  have e := (Finset.single_le_sum (f := fun j =>
    |(T * C * G * K') i j| * Real.exp (a * dist (s i) (x j)))
    (fun _ _ => by positivity) (Finset.mem_univ j)).trans h
  rw [abs_mul, abs_of_nonneg ht, neg_mul, Real.exp_neg, ← div_eq_mul_inv,
    le_div_iff₀ (Real.exp_pos _), mul_assoc]
  exact (mul_le_mul_of_nonneg_left e ht).trans_eq (by ring)

end MBL.Scale
