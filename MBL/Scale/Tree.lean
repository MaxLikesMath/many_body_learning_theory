import MBL.Scale.Source
import Mathlib.Algebra.GeomSum

/-! Propositions 10–12. A repeated transmission eigenfunction replaces
the spin. We work with the two descendant branches below the common ancestor. -/
noncomputable section
namespace MBL.Scale
open Finset
variable {X J : Type} [Fintype X]

/-- Conditional expectation after n transitions. -/
def branch (P : X → X → ℝ) (f : X → ℝ) : ℕ → X → ℝ
  | 0 => f
  | n+1 => fun x => ∑ y, P x y * branch P f n y

theorem transmission (P : X → X → ℝ) (f : X → ℝ) (r : ℝ)
    (he : ∀ x, ∑ y, P x y * f y = r * f x) (n : ℕ) (x : X) :
    branch P f n x = r^n * f x := by
  induction n generalizing x with
  | zero => simp [branch]
  | succ n ih =>
    simp_rw [branch, ih, mul_left_comm (P x _) (r^n), ← Finset.mul_sum, he]
    ring

/-- Given the ancestor, the two branches are independent. Their joint
moment is therefore a mixture of products of branch means. -/
theorem tree_pair (P : X → X → ℝ) (f μ : X → ℝ) (r : ℝ)
    (he : ∀ x, ∑ y, P x y * f y = r * f x) (hn : ∑ x, μ x * f x ^ 2 = 1)
    (l : ℕ) :
    ∑ x, μ x * branch P f l x * branch P f l x = r^(2*l) := by
  simp_rw [transmission P f r he, show ∀ x, μ x * (r^l * f x) * (r^l * f x) =
    r^(2*l) * (μ x * f x ^ 2) from fun x => by rw [mul_comm 2 l, pow_mul]; ring,
    ← Finset.mul_sum, hn, mul_one]

def exponent (b r : ℝ) := -2 * Real.log |r| / Real.log b

theorem block_power {b r : ℝ} (hb : 1 < b) (hr : r ≠ 0) (l : ℕ) :
    r^(2*l) = (b^l) ^ (-exponent b r) := by
  have hb' : 0 < b := by linarith
  have e : b ^ (-exponent b r) = r^2 := by
    rw [Real.rpow_def_of_pos hb', exponent,
      show Real.log b * -(-2 * Real.log |r| / Real.log b) = 2 * Real.log |r| by
        have := (Real.log_pos hb).ne'
        field_simp,
      two_mul, Real.exp_add, Real.exp_log (abs_pos.mpr hr), ← sq, sq_abs]
  rw [← Real.rpow_natCast_mul hb'.le, mul_comm (l:ℝ), Real.rpow_mul_natCast hb'.le,
    e, pow_mul]

/-- The shell at height l+1 is the new block minus the previous one. -/
theorem shell_count {s t : Finset J} [DecidableEq J] (h : s ⊆ t) {b l : ℕ}
    (hs : s.card = b^l) (ht : t.card = b^(l+1)) :
    (t \ s).card = (b-1) * b^l := by
  rw [card_sdiff h, hs, ht, Nat.sub_mul, one_mul, pow_succ, mul_comm]

/-- Sum an arbitrary geometric profile on nested ancestral blocks. -/
theorem tree_sum [DecidableEq J] (S : ℕ → Finset J) (j : J) (b : ℕ)
    (hb : 0 < b) (h0 : S 0 = {j}) (hs : ∀ l, S l ⊆ S (l+1))
    (hn : ∀ l, (S l).card = b^l) (f : J → ℝ) (x : ℝ) (hf : f j = 1)
    (hc : ∀ l, ∀ i ∈ S (l+1) \ S l, f i = x^(l+1)) (L : ℕ) :
    ∑ i ∈ S L, f i = 1 + ((b:ℝ)-1)/b * ∑ l ∈ range L, ((b:ℝ)*x)^(l+1) := by
  induction L with
  | zero => simp [h0,hf]
  | succ L ih =>
    have e : ∑ i ∈ S (L+1) \ S L, f i =
        ((b:ℝ)-1)/b * ((b:ℝ)*x)^(L+1) := by
      rw [sum_congr rfl (hc L), sum_const, nsmul_eq_mul, shell_count (hs L) (hn L) (hn (L+1)),
        Nat.cast_mul, Nat.cast_sub hb, Nat.cast_one, Nat.cast_pow, mul_pow, pow_succ (b:ℝ)]
      have : (b:ℝ) ≠ 0 := by positivity
      field_simp
      ring
    rw [← sum_sdiff (hs L), ih, e, sum_range_succ]
    ring

theorem tree_thresholds [DecidableEq J] (S : ℕ → Finset J) (j : J) (b : ℕ)
    (hb : 0 < b) (h0 : S 0 = {j}) (hs : ∀ l, S l ⊆ S (l+1))
    (hn : ∀ l, (S l).card = b^l) (m : J → ℝ) (r : ℝ) (hf : m j = 1)
    (hc : ∀ l, ∀ i ∈ S (l+1) \ S l, m i = r^(2*(l+1))) (L : ℕ) :
    (∑ i ∈ S L, m i = 1 + ((b:ℝ)-1)/b * ∑ l ∈ range L, ((b:ℝ)*r^2)^(l+1)) ∧
    (∑ i ∈ S L, m i ^ 2 = 1 + ((b:ℝ)-1)/b * ∑ l ∈ range L, ((b:ℝ)*r^4)^(l+1)) := by
  constructor
  · exact tree_sum S j b hb h0 hs hn m (r^2) hf (by
      intro l i hi
      rw [hc l i hi, pow_mul]) L
  · apply tree_sum S j b hb h0 hs hn (fun i => m i ^ 2) (r^4) (by simp [hf]) _ L
    intro l i hi
    change m i ^ 2 = _
    rw [hc l i hi, ← pow_mul, ← pow_mul, show 2*(l+1)*2 = 4*(l+1) by ring]

/-- Finite bounds with constants independent of L. -/
theorem regimes (x : ℝ) (hx : 0 ≤ x) (L : ℕ) :
    let s := ∑ l ∈ range (L+1), x^l
    (x < 1 → s ≤ 1 / (1-x)) ∧ (x = 1 → s = L+1) ∧
    (1 < x → x^L ≤ s ∧ s ≤ x^L * (x/(x-1))) := by
  intro s
  have e : s * (x-1) = x^(L+1)-1 := geom_sum_mul x _
  refine ⟨fun h => ?_, fun h => ?_, fun h => ⟨?_, ?_⟩⟩
  · rw [le_div_iff₀ (by linarith : 0 < 1-x)]
    nlinarith [pow_nonneg hx (L+1)]
  · simp [s,h]
  · exact single_le_sum (f := fun i => x^i) (fun i _ => pow_nonneg hx _) (mem_range.mpr (by omega))
  · rw [← mul_div_assoc, le_div_iff₀ (by linarith : 0 < x-1), e, pow_succ]
    linarith

/-- The two growth ratios, in terms of the correlation exponent. -/
theorem ratios {b r : ℝ} (hb : 1 < b) (hr : r ≠ 0) :
    b * r^2 = b ^ (1 - exponent b r) ∧ b * r^4 = b ^ (1 - 2 * exponent b r) := by
  have h : 0 < b := by linarith
  have e := block_power hb hr 1
  rw [pow_one, mul_one] at e
  constructor
  · rw [sub_eq_add_neg, Real.rpow_add h, Real.rpow_one, e]
  · rw [show 1-2*exponent b r = 1+(-exponent b r + -exponent b r) by ring,
      Real.rpow_add h, Real.rpow_add h, Real.rpow_one, ← e]
    ring

/-- Arbitrary labels and conditional laws. A one-site conditional mean
produces that feature's entire column of raw cross moments. -/
theorem local_source {Y : Type} [Fintype Y] (P : X → ℝ) (u : J → X → ℝ) (i j : J)
    (law : X → Y → ℝ) (label : Y → ℝ) (h : ∀ x, ∑ y, law x y * label y = u i x) :
    ∑ x, ∑ y, P x * law x y * label y * u j x = ∑ x, P x * u j x * u i x := by
  apply sum_congr rfl
  intro x _
  rw [← h x, Finset.mul_sum]
  exact sum_congr rfl fun _ _ => by ring

theorem shell_bounds (S : Finset J) (m : J → ℝ) {r d α c C a A : ℝ}
    (hr : 0 < r) (hs : c * r^d ≤ S.card) (ht : (S.card : ℝ) ≤ C * r^d)
    (ha : 0 ≤ a)
    (lo : ∀ i ∈ S, a * r^(-α) ≤ |m i|) (hi : ∀ i ∈ S, |m i| ≤ A * r^(-α)) :
    c * a^2 * r^(d-2*α) ≤ ∑ i ∈ S, m i ^ 2 ∧
    ∑ i ∈ S, m i ^ 2 ≤ C * A^2 * r^(d-2*α) := by
  have e (x y : ℝ) : x*y^2*r^(d-2*α) = x*r^d*(y*r^(-α))^2 := by
    rw [show d-2*α = d+(-α + -α) by ring, Real.rpow_add hr, Real.rpow_add hr]
    ring
  rw [e,e C A]
  constructor
  · refine (mul_le_mul_of_nonneg_right hs (sq_nonneg _)).trans ?_
    rw [← nsmul_eq_mul, ← sum_const]
    exact sum_le_sum fun i h => (pow_le_pow_left₀ (by positivity) (lo i h) 2).trans_eq (sq_abs _)
  · refine le_trans ?_ (mul_le_mul_of_nonneg_right ht (sq_nonneg _))
    rw [← nsmul_eq_mul, ← sum_const]
    exact sum_le_sum fun i h => (sq_abs _).symm.le.trans
      (pow_le_pow_left₀ (abs_nonneg _) (hi i h) 2)

end MBL.Scale
