import MBL.Blog.Products

/-! Parts 2–4. Weighted generators, product eigenfunctions and the actual
step recurrence. These are different from multiplication operators and
from the sequence of probabilistic cuts called MBL.Clock. -/
noncomputable section
namespace MBL.Blog
open Finset

section Walk
variable {A : Type} [Fintype A]

def generator (q : A → A → ℝ) (f : A → ℝ) (x : A) :=
  ∑ y, q x y * (f x - f y)

theorem dirichlet (μ : A → ℝ) (q : A → A → ℝ)
    (balance : ∀ x y, μ x * q x y = μ y * q y x) (f g : A → ℝ) :
    ∑ x, μ x * f x * generator q g x =
      (∑ x, ∑ y, μ x * q x y * (f x - f y) * (g x - g y)) / 2 := by
  simp only [generator, Finset.mul_sum]
  rw [eq_div_iff (by norm_num : (2:ℝ) ≠ 0), mul_two]
  conv_lhs => rhs; rw [sum_comm]
  rw [← sum_add_distrib]
  apply sum_congr rfl
  intro x _
  rw [← sum_add_distrib]
  apply sum_congr rfl
  intro y _
  rw [balance, show μ x * f x * (q x y * (g x - g y)) =
    μ x * q x y * f x * (g x - g y) by ring, balance]
  ring

theorem reversible (μ : A → ℝ) (q : A → A → ℝ)
    (balance : ∀ x y, μ x * q x y = μ y * q y x) (f g : A → ℝ) :
    ∑ x, μ x * f x * generator q g x = ∑ x, μ x * g x * generator q f x := by
  rw [dirichlet μ q balance, dirichlet μ q balance g]
  congr 1
  exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => by ring
end Walk

variable {D : Type} [Fintype D] [DecidableEq D] {X I : D → Type}
    [∀ i, Fintype (X i)] [∀ i, DecidableEq (I i)]
    (B : ∀ i, Orbital (X i) (I i))

def independent (q : ∀ i, X i → X i → ℝ) (f : (∀ i, X i) → ℝ) (x : ∀ i, X i) :=
  ∑ i, ∑ u, q i (x i) u * (f x - f (Function.update x i u))

theorem product_eigen (q : ∀ i, X i → X i → ℝ) (freq : ∀ i, I i → ℝ)
    (eig : ∀ i a x, generator (q i) ((B i).φ a) x = freq i a * (B i).φ a x)
    (a : ∀ i, I i) (x : ∀ i, X i) :
    independent q ((Orbital.product B).φ a) x =
      (∑ i, freq i (a i)) * (Orbital.product B).φ a x := by
  rw [independent, sum_mul]
  apply sum_congr rfl
  intro i _
  let c := ∏ j ∈ univ.erase i, (B j).φ (a j) (x j)
  have e : (Orbital.product B).φ a x = (B i).φ (a i) (x i) * c :=
    (mul_prod_erase _ _ (mem_univ i)).symm
  have r (u : X i) : (Orbital.product B).φ a (Function.update x i u) =
      (B i).φ (a i) u * c := by
    change (∏ j, (B j).φ (a j) (Function.update x i u j)) = _
    rw [← mul_prod_erase _ _ (mem_univ i), Function.update_same]
    congr 1
    exact prod_congr rfl fun j hj => by rw [Function.update_noteq (mem_erase.mp hj).1]
  simp_rw [e, r, ← sub_mul, ← mul_assoc, ← sum_mul]
  rw [← eig]
  rfl

section Computation
variable {Y : ℕ → Type}
def run (step : ∀ j, Y j → (∀ i, X i) → Y (j+1)) (x : Y 0) (v : ∀ i, X i) :
    ∀ j, Y j
  | 0 => x
  | j+1 => step j (run step x v j) v

def pastSites (sites : ℕ → Finset D) : ℕ → Finset D
  | 0 => ∅
  | j+1 => pastSites sites j ∪ sites j

omit [∀ i, Fintype (X i)] [Fintype D] in
theorem run_reads (step : ∀ j, Y j → (∀ i, X i) → Y (j+1)) (sites : ℕ → Finset D)
    (hs : ∀ j y v w, (∀ i ∈ sites j, v i = w i) → step j y v = step j y w)
    (x : Y 0) (v w : ∀ i, X i) (j : ℕ) (h : ∀ i ∈ pastSites sites j, v i = w i) :
    run step x v j = run step x w j := by
  induction j with
  | zero => rfl
  | succ j ih =>
    rw [run, run, ih (fun i hi => h i (mem_union_left _ hi))]
    exact hs _ _ _ _ (fun i hi => h i (mem_union_right _ hi))

theorem clocked_causality [∀ i, Fintype (I i)]
    (step : ∀ j, Y j → (∀ i, X i) → Y (j+1)) (sites : ℕ → Finset D)
    (hs : ∀ j y v w, (∀ i ∈ sites j, v i = w i) → step j y v = step j y w)
    (x : Y 0) (j : ℕ) (read : Y j → ℝ)
    (a : ∀ i, I i) (ha : ¬ active B a ⊆ pastSites sites j) :
    (Orbital.product B).coef (fun v => read (run step x v j)) a = 0 :=
  causality B _ _ (fun v w h => congrArg read (run_reads step sites hs x v w j h)) a ha
end Computation
end MBL.Blog
