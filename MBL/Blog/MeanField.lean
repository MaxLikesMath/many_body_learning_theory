import MBL.Blog.Products
import MBL.Scale.Source

/-! Part 3. Fixed point means the exact coordinate equations, with an
arbitrary positive normalizer per atom. No minimizer or uniqueness assumption. -/
noncomputable section
namespace MBL.Blog
open Finset Scale
variable {D : Type} [Fintype D] [DecidableEq D] {X I : D → Type}
  [∀ i, Fintype (X i)] [∀ i, Fintype (I i)] [∀ i, DecidableEq (I i)]
  (B : ∀ i, Orbital (X i) (I i))

def interaction (L : (∀ i, X i) → ℝ) :=
  (Orbital.product B).expand (fun a => if 2 ≤ (active B a).card then
    (Orbital.product B).coef L a else 0)

theorem no_first_correction (L : (∀ i, X i) → ℝ) (i : D) :
    retain B {i} (interaction B L) = 0 := by
  rw [retain_expansion, interaction, Orbital.recover]
  funext x
  apply sum_eq_zero
  intro a _
  by_cases h : active B a ⊆ {i}
  · have hc : (active B a).card ≤ 1 := (card_le_card h).trans_eq (card_singleton i)
    simp [h, show ¬ 2 ≤ (active B a).card by omega]
  · simp [h]

theorem count_sites (S : Finset D) (z : ℝ) :
    (∑ i : D, if S ⊆ {i} then z else 0) + (if 2 ≤ S.card then z else 0) =
      z + ((Fintype.card D : ℝ)-1) * (if S ⊆ ∅ then z else 0) := by
  by_cases he : S = ∅
  · simp [he]
    ring
  by_cases hs : S.card = 1
  · obtain ⟨j,rfl⟩ := card_eq_one.mp hs
    simp
  have h : 2 ≤ S.card := by have := card_pos.mpr (nonempty_iff_ne_empty.mpr he); omega
  have hn (i : D) : ¬ S ⊆ {i} := by
    intro hi
    have := card_le_card hi
    rw [card_singleton] at this
    omega
  simp [h,hn,he]

theorem site_energy (L : (∀ i, X i) → ℝ) (v : ∀ i, X i) :
    (∑ i, retain B {i} L v) + interaction B L v =
    L v + ((Fintype.card D : ℝ)-1) * ∑ x, (Orbital.product B).μ x * L x := by
  let A := Orbital.product B
  have e : ∑ x, A.μ x * L x = retain B ∅ L v := by simp [retain,A]
  rw [e]
  simp_rw [retain_expansion]
  conv_rhs => lhs; rw [← A.reconstruct L]
  simp only [interaction, Orbital.expand, Finset.mul_sum, ite_mul, zero_mul]
  rw [sum_comm, ← sum_add_distrib, ← sum_add_distrib]
  exact sum_congr rfl fun a _ => count_sites (active B a) _

theorem mean_field (L : (∀ i, X i) → ℝ) (p : ∀ i, X i → ℝ) (t : ℝ)
    (z : D → ℝ) (hz : ∀ i, 0 < z i)
    (fixed : ∀ i v, (B i).μ (v i) * z i = p i (v i) * Real.exp (-t * retain B {i} L v)) :
    prob (fun v => (∏ i, p i (v i)) * Real.exp (-t * L v)) =
      prob ((Orbital.product B).weight (interaction B L) t) := by
  let A := Orbital.product B
  let c := ((Fintype.card D : ℝ)-1) * ∑ x, A.μ x * L x
  let k := (∏ i, z i) * Real.exp (t*c)
  have hk : k ≠ 0 := (mul_pos (prod_pos (fun i _ => hz i)) (Real.exp_pos _)).ne'
  have h (v : ∀ i, X i) : (∏ i, p i (v i)) * Real.exp (-t * L v) =
      A.weight (interaction B L) t v * k := by
    have hm : A.μ v * (∏ i, z i) = (∏ i, p i (v i)) * Real.exp (-t * ∑ i, retain B {i} L v) := by
      simp only [A, Orbital.product, Finset.mul_sum, Real.exp_sum, ← prod_mul_distrib]
      exact prod_congr rfl fun i _ => fixed i v
    have he : -t * L v = -t * (∑ i, retain B {i} L v) + (-t * interaction B L v + t*c) := by
      have e : (∑ i, retain B {i} L v) + interaction B L v = L v + c := site_energy B L v
      linear_combination t * e
    rw [he, Real.exp_add, ← mul_assoc, ← hm, Real.exp_add]
    unfold Orbital.weight k
    ring
  funext v
  simp only [prob, mass, h, ← Finset.sum_mul]
  exact mul_div_mul_right _ _ hk

/-- Integrating a conditional average recovers the original expectation. -/
theorem total_retain (S : Finset D) (f : (∀ i, X i) → ℝ) :
    ∑ x, (Orbital.product B).μ x * retain B S f x =
      ∑ x, (Orbital.product B).μ x * f x := by
  let A := Orbital.product B
  have e : A.coef (retain B S f) A.unit = A.coef f A.unit := by
    rw [retain_expansion, Orbital.recover, if_pos]
    simp [active,A,Orbital.product]
  simpa only [Orbital.coef, A.constant, mul_one] using e

theorem atom_marginal (i : D) (v : ∀ i, X i) (h : (∀ i, X i) → ℝ) [DecidableEq (X i)] :
    ∑ x, (Orbital.product B).μ x * (if x i = v i then h x else 0) =
      (B i).μ (v i) * retain B {i} h v := by
  let A := Orbital.product B
  let f := fun x : ∀ j, X j => if x i = v i then h x else 0
  have e (x : ∀ j, X j) : retain B {i} f x =
      (if x i = v i then 1 else 0) * retain B {i} h v := by
    simp only [retain, f, mem_singleton, if_true]
    split
    · rename_i he
      rw [one_mul]
      apply sum_congr rfl
      intro y _
      congr 2
      funext j
      by_cases hj : j = i
      · subst j; simp [he]
      · simp [hj]
    · simp
  have a : ∑ x, A.μ x * (if x i = v i then 1 else 0) = (B i).μ (v i) := by
    let F := fun j (u : X j) => (B j).μ u *
      (if hj : j = i then (if hj ▸ u = v i then (1:ℝ) else 0) else 1)
    have b (x : ∀ j, X j) : ∏ j, F j (x j) = A.μ x * (if x i = v i then 1 else 0) := by
      simp only [F, prod_mul_distrib]
      congr 1
      rw [prod_eq_single_of_mem i (mem_univ _) (fun j _ hj => by simp [hj])]
      simp
    simp_rw [← b]
    rw [← Fintype.prod_sum F, prod_eq_single_of_mem i (mem_univ _)]
    · simp [F]
    · intro j _ hj
      simp [F, hj, (B j).normalized]
  rw [← total_retain B {i} f]
  simp_rw [e, ← mul_assoc, ← Finset.sum_mul]
  rw [a]

/-- The posterior marginal in Proposition 4 with the actual normalizer. -/
theorem corrected_marginal (L : (∀ i, X i) → ℝ) (p : ∀ i, X i → ℝ) (t : ℝ)
    (z : D → ℝ) (hz : ∀ i, 0 < z i)
    (fixed : ∀ i v, (B i).μ (v i) * z i = p i (v i) * Real.exp (-t * retain B {i} L v))
    (i : D) [DecidableEq (X i)] (x : ∀ i, X i) :
    let w := fun v => (∏ j, p j (v j)) * Real.exp (-t * L v)
    (∑ v, if v i = x i then prob w v else 0) =
      (B i).μ (x i) * retain B {i} (fun v => Real.exp (-t * interaction B L v)) x /
        (Orbital.product B).Z (interaction B L) t := by
  intro w
  have e : prob w = _ := mean_field B L p t z hz fixed
  rw [e, ← atom_marginal, Finset.sum_div]
  apply sum_congr rfl
  intro v _
  by_cases h : v i = x i <;> simp [h, prob, Orbital.Z, Orbital.weight]

end MBL.Blog
