import MBL.FiniteOrder

/-! Partial averaging in heterogeneous orbital products. This one identity
underlies the mean-field, causality, and receptive field calculations. -/
noncomputable section
namespace MBL.Blog
open Finset
variable {D : Type} [Fintype D] [DecidableEq D] {X I : D → Type}
  [∀ i, Fintype (X i)] [∀ i, Fintype (I i)] [∀ i, DecidableEq (I i)]
  (B : ∀ i, Orbital (X i) (I i))

def active (a : ∀ i, I i) := univ.filter (fun i => a i ≠ (B i).unit)

def retain (S : Finset D) (f : (∀ i, X i) → ℝ) (x : ∀ i, X i) :=
  ∑ y, (Orbital.product B).μ y * f (fun i => if i ∈ S then x i else y i)

omit [∀ i, Fintype (I i)] in
theorem retained_mode (S : Finset D) (a : ∀ i, I i) (x : ∀ i, X i) :
    retain B S ((Orbital.product B).φ a) x =
      if active B a ⊆ S then (Orbital.product B).φ a x else 0 := by
  let F := fun i (u : X i) => (B i).μ u * (B i).φ (a i) (if i ∈ S then x i else u)
  have h : retain B S ((Orbital.product B).φ a) x = ∏ i, ∑ u, F i u := by
    rw [Fintype.prod_sum F]
    simp only [retain, F, Orbital.product, prod_mul_distrib]
  rw [h]
  have outside (i : D) (hi : i ∉ S) :
      ∑ u, F i u = if a i = (B i).unit then 1 else 0 := by
    simpa [F,hi,(B i).constant] using (B i).orth (a i) (B i).unit
  split
  · rename_i hs
    apply prod_congr rfl
    intro i _
    change ∑ u, F i u = (B i).φ (a i) (x i)
    by_cases hi : i ∈ S
    · simp [F,hi,← sum_mul,(B i).normalized]
    · have e : a i = (B i).unit := by
        by_contra hn
        exact hi (hs (mem_filter.mpr ⟨mem_univ i,hn⟩))
      rw [outside i hi, if_pos e, e, (B i).constant]
  · rename_i hs
    obtain ⟨i,hi,hn⟩ := not_subset.mp hs
    exact prod_eq_zero (mem_univ i) ((outside i hn).trans (if_neg (mem_filter.mp hi).2))

theorem retain_expansion (S : Finset D) (f : (∀ i, X i) → ℝ) :
    retain B S f = (Orbital.product B).expand
      (fun a => if active B a ⊆ S then (Orbital.product B).coef f a else 0) := by
  let A := Orbital.product B
  funext x
  conv_lhs => rw [← A.reconstruct f]
  simp only [retain, Orbital.expand, Finset.mul_sum]
  rw [sum_comm]
  apply sum_congr rfl
  intro a _
  change (∑ y, A.μ y * (A.coef f a * A.φ a (fun i => if i ∈ S then x i else y i))) = _
  simp_rw [mul_left_comm (A.μ _) (A.coef f a), ← Finset.mul_sum]
  change A.coef f a * retain B S (A.φ a) x = _
  rw [retained_mode]
  split <;> simp [A]

/-- S contains all sites read by this scalar observable. -/
def readsOnly (S : Finset D) (f : (∀ i, X i) → ℝ) :=
  ∀ x y, (∀ i ∈ S, x i = y i) → f x = f y

theorem causality (S : Finset D) (f : (∀ i, X i) → ℝ) (h : readsOnly S f)
    (a : ∀ i, I i) (ha : ¬ active B a ⊆ S) : (Orbital.product B).coef f a = 0 := by
  have hr : retain B S f = f := by
    funext x
    have e (y : ∀ i, X i) : f (fun i => if i ∈ S then x i else y i) = f x :=
      h _ _ (fun i hi => if_pos hi)
    simp only [retain, e, ← Finset.sum_mul, (Orbital.product B).normalized, one_mul]
  rw [← hr, retain_expansion]
  rw [Orbital.recover, if_neg ha]

theorem receptive_field {V J : Type} [Fintype V] [DecidableEq J] (C : Orbital V J)
    (S : Finset D) (g : V → (∀ i, X i) → ℝ) (h : ∀ v, readsOnly S (g v))
    (a : ∀ i, I i) (ha : ¬ active B a ⊆ S) (j : J) :
    C.G (Orbital.product B) g a j = 0 := by
  change ∑ v, C.μ v * C.φ j v * (Orbital.product B).coef (g v) a = 0
  exact sum_eq_zero fun v _ => by rw [causality B S _ (h v) a ha, mul_zero]

section Layers
variable {A U P Q Y : Type} [Fintype A] [Fintype U] [DecidableEq P] [DecidableEq Q]
    (past : Orbital A P) (step : Orbital U Q)

def pairBasis : Orbital (A × U) (P × Q) where
  labels := Equiv.prodCongr past.labels step.labels
  μ := fun x => past.μ x.1 * step.μ x.2
  pos := fun x => mul_pos (past.pos _) (step.pos _)
  φ := fun a x => past.φ a.1 x.1 * step.φ a.2 x.2
  unit := (past.unit,step.unit)
  constant := by intro x; simp [past.constant,step.constant]
  orth := by
    rintro ⟨a,b⟩ ⟨c,d⟩
    rw [Fintype.sum_prod_type]
    have h := congrArg₂ (· * ·) (past.orth a c) (step.orth b d)
    simp only [Finset.sum_mul, Finset.mul_sum] at h
    rw [sum_comm] at h
    refine Eq.trans ?_ (h.trans ?_)
    · exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => by ring
    · by_cases ha : a = c <;> by_cases hb : b = d <;> simp [ha,hb]

theorem composition (s : A → Y) (Uτ : Y → U → ℝ) (γ : P) (ζ : Q) :
    (pairBasis past step).coef (fun x => Uτ (s x.1) x.2) (γ,ζ) =
      past.coef (fun x => step.coef (Uτ (s x)) ζ) γ := by
  simp only [Orbital.coef, pairBasis, Fintype.sum_prod_type, Finset.mul_sum]
  exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => by ring
end Layers
end MBL.Blog
