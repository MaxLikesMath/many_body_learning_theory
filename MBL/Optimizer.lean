import MBL.Blog.Local

/-! Optimizer steps on finite tables. The sample index X can include an output
coordinate. The index I can include separate uses of a shared weight. -/
noncomputable section
namespace MBL.Optimizer
open Finset

variable {X I : Type}

/-- Finite changes of products include a simultaneous-change term. -/
theorem change_product (old new : X) (f g : X → ℝ) :
    f new * g new - f old * g old =
      f old * (g new - g old) + (f new - f old) * g old +
      (f new - f old) * (g new - g old) := by ring

variable [Fintype X] [Fintype I]

/-- Pair a signal a with an incoming feature h times a downstream response s.
The data weights q need not be the orbital reference weights. -/
def field (q a h s : X → ℝ) := ∑ x, q x * a x * (h x * s x)

/-- A pair of input modes drives the update by the tensor times measured moments. -/
theorem mode_pair [DecidableEq I] (B : Orbital X I) (q a : X → ℝ) (i j : I) :
    field q a (B.φ i) (B.φ j) =
      ∑ k, B.tensor i j k * ∑ x, q x * a x * B.φ k x := by
  unfold field
  simp_rw [B.multiply i j, mul_sum]
  rw [sum_comm]
  apply sum_congr rfl
  intro k _
  apply sum_congr rfl
  intro x _
  ring

theorem center (q n h s : X → ℝ) (c : ℝ) (orth : ∑ x, q x * n x * h x = 0) :
    field q n h (fun x => s x - c) = field q n h s := by
  unfold field
  simp_rw [mul_sub, sum_sub_distrib, ← mul_assoc, ← sum_mul, orth, zero_mul, sub_zero]

/-- For any exact product expansion of a finite output change, test against
a signal orthogonal to all old sources. Constant suffixes then disappear. -/
theorem transport (q n df : X → ℝ) (h s : I → X → ℝ) (d c : I → ℝ)
    (expand : ∀ x, df x = ∑ i, d i * (h i x * s i x))
    (orth : ∀ i, ∑ x, q x * n x * h i x = 0) :
    ∑ x, q x * n x * df x =
      ∑ i, d i * field q n (h i) (fun x => s i x - c i) := by
  simp_rw [expand, mul_sum]
  rw [sum_comm]
  apply sum_congr rfl
  intro i _
  rw [center q n (h i) (s i) (c i) (orth i)]
  unfold field
  rw [mul_sum]
  apply sum_congr rfl
  intro x _
  ring

def work (d u w : I → ℝ) := ∑ i, d i * u i * w i

/-- The realized scale d is held fixed, including for an adaptive optimizer.
u is the force of the inaccessible signal, v the visible force, b batch
fluctuation and m the signed contribution of saved first moments. -/
theorem split_work (d u v b m : I → ℝ) :
    work d u (fun i => u i + v i + b i + m i) =
      work d u u + work d u v + work d u b + work d u m := by
  simp only [work, mul_add, sum_add_distrib]

theorem remove_self (d u w : I → ℝ) (hd : ∀ i, 0 ≤ d i) :
    work d u w ≤ work d u (fun i => u i + w i) := by
  simp only [work, mul_add, sum_add_distrib]
  apply le_add_of_nonneg_left
  apply sum_nonneg
  intro i _
  rw [mul_assoc]
  exact mul_nonneg (hd i) (mul_self_nonneg _)

/-- Negative signed progress requires strictly more squared force in the
combined opposing terms than in the inaccessible signal itself. -/
theorem reversal (d u w : I → ℝ) (hd : ∀ i, 0 ≤ d i)
    (neg : work d u (fun i => u i + w i) < 0) :
    work d u u < work d w w := by
  have h : work d w w - work d u u + 2 * work d u (fun i => u i + w i) =
      ∑ i, d i * (u i + w i)^2 := by
    unfold work
    rw [← sum_sub_distrib, mul_sum, ← sum_add_distrib]
    apply sum_congr rfl
    intro i _
    ring
  have hn : 0 ≤ ∑ i, d i * (u i + w i)^2 :=
    sum_nonneg (fun i _ => mul_nonneg (hd i) (sq_nonneg _))
  linarith

end MBL.Optimizer
