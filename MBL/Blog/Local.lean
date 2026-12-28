import MBL.FiniteBasis

/-! Part 1. Fix an alternative value at each site of a heterogeneous product.
The Boolean lattice indexes sets of changes, not the atom alphabets. -/
noncomputable section
namespace MBL.Blog
open Finset
variable {D : Type} [DecidableEq D]

def difference (f : Finset D → ℝ) (S : Finset D) :=
  ∑ A ∈ S.powerset, (-1 : ℝ)^(S.card - A.card) * f A

theorem difference_insert (f : Finset D → ℝ) (S : Finset D) (i : D) (hi : i ∉ S) :
    difference f (insert i S) =
      difference (fun A => f (insert i A)) S - difference f S := by
  unfold difference
  rw [sum_powerset_insert hi, card_insert_of_not_mem hi, sub_eq_add_neg, add_comm _ (-_),
    ← sum_neg_distrib]
  congr 1
  · apply sum_congr rfl
    intro A h
    have hle := card_le_card (mem_powerset.mp h)
    rw [show S.card + 1 - A.card = S.card - A.card + 1 by omega, pow_succ]
    ring
  · apply sum_congr rfl
    intro A h
    rw [card_insert_of_not_mem (fun ha => hi (mem_powerset.mp h ha)), Nat.add_sub_add_right]

theorem local_expansion (f : Finset D → ℝ) (S : Finset D) :
    ∑ A ∈ S.powerset, difference f A = f S := by
  induction S using Finset.induction_on generalizing f with
  | empty => simp [difference]
  | @insert i S hi ih =>
    rw [sum_powerset_insert hi]
    have h : ∑ A ∈ S.powerset, difference f (insert i A) =
        ∑ A ∈ S.powerset, (difference (fun T => f (insert i T)) A - difference f A) :=
      sum_congr rfl fun A ha => difference_insert _ _ _ (fun h => hi (mem_powerset.mp ha h))
    rw [h, sum_sub_distrib, ih, ih]
    ring

theorem local_unique (f c : Finset D → ℝ) (h : ∀ S, ∑ A ∈ S.powerset, c A = f S) :
    c = difference f := by
  funext S
  induction S using Finset.strongInductionOn with
  | _ S ih =>
    have e := (h S).trans (local_expansion f S).symm
    have hs : S ∈ S.powerset := mem_powerset.mpr (Subset.refl _)
    rw [← add_sum_erase _ _ hs, ← add_sum_erase _ (difference f) hs] at e
    have a : ∑ A ∈ S.powerset.erase S, c A = ∑ A ∈ S.powerset.erase S, difference f A := by
      apply sum_congr rfl
      intro A ha
      obtain ⟨hne,hm⟩ := mem_erase.mp ha
      exact ih A (Finset.ssubset_iff_subset_ne.mpr ⟨mem_powerset.mp hm,hne⟩)
    rw [a] at e
    exact add_right_cancel e

variable {X : D → Type}
def changeAt (p v : ∀ i, X i) (S : Finset D) : ∀ i, X i := fun i => if i ∈ S then v i else p i

theorem anchored [Fintype D] (f : (∀ i, X i) → ℝ) (p v : ∀ i, X i) :
    ∑ S ∈ (univ : Finset D).powerset, difference (f ∘ changeAt p v) S = f v := by
  rw [local_expansion, Function.comp_apply, show changeAt p v univ = v by funext; simp [changeAt]]

def localMin (L : (∀ i, X i) → ℝ) (p : ∀ i, X i) (r : ℕ) :=
  ∀ S : Finset D, S.card ≤ r → ∀ v, L p ≤ L (changeAt p v S)

theorem nested {L : (∀ i, X i) → ℝ} {p : ∀ i, X i} {r s : ℕ} (h : r ≤ s) :
    localMin L p s → localMin L p r := fun hs S hS => hs S (hS.trans h)

theorem full_radius [Fintype D] (L : (∀ i, X i) → ℝ) (p : ∀ i, X i) :
    localMin L p (Fintype.card D) ↔ ∀ v, L p ≤ L v := by
  constructor
  · intro h v
    simpa [show changeAt p v univ = v by funext; simp [changeAt]] using h univ (le_of_eq card_univ) v
  · exact fun h _ _ _ => h _

end MBL.Blog
