import MBL.Scale.Cost
import MBL.Effective

/-! Part 6. The sufficient statistic can be a complete function table.
Information here is KL divergence. It is distinct from Cut.K in Clocked. -/
noncomputable section
namespace MBL.Blog
open Scale Finset
variable {A B S T : Type} [Fintype A] [Fintype B] [DecidableEq S] [DecidableEq T]

def pushLaw (p : A → ℝ) (s : A → S) (y : S) :=
  ∑ a ∈ univ.filter (fun a => s a = y), p a

def updated (p z : A → ℝ) := prob (fun a => p a * z a)

/-- Proposition 13 includes a statistic with a possibly infinite codomain,
such as a complete output coefficient vector. -/
theorem fiber_weight (p : A → ℝ) (s : A → S) (z : S → ℝ) (y : S) :
    pushLaw (updated p (z ∘ s)) s y =
      pushLaw p s y * z y / ∑ a, p a * z (s a) := by
  simp only [pushLaw, updated, prob, mass, Function.comp_apply, ← sum_div, sum_mul]
  congr 1
  exact sum_congr rfl fun a ha => by rw [(mem_filter.mp ha).2]

theorem output_posterior (p : A → ℝ) (c : A → S) (L : S → ℝ) (t : ℝ) (y : S) :
    pushLaw (prob (fun a => p a * Real.exp (-t * L (c a)))) c y =
    pushLaw p c y * Real.exp (-t * L y) / evidence p t (L ∘ c) :=
  fiber_weight p c (fun z => Real.exp (-t * L z)) y

theorem push_expect [Fintype S] (p : A → ℝ) (s : A → S) (f : S → ℝ) :
    ∑ y, pushLaw p s y * f y = ∑ a, p a * f (s a) := by
  rw [← sum_fiberwise univ s (fun a => p a * f (s a))]
  apply sum_congr rfl
  intro y _
  rw [pushLaw, sum_mul]
  exact sum_congr rfl fun a ha => by rw [(mem_filter.mp ha).2]

theorem push_updated [Fintype S] (p : A → ℝ) (s : A → S) (z : S → ℝ) :
    pushLaw (updated p (z ∘ s)) s = updated (pushLaw p s) z := by
  funext y
  rw [fiber_weight, ← push_expect]
  rfl

/-- Proposition 14. Normalize the full prefix/suffix law before pushing it
onto the table. The same suffix is used for every example in the table. -/
theorem table_posterior (p : A → ℝ) (s : A → S) (tail : S → B → ℝ) (y : S) :
    pushLaw (prob (fun x : A × B => p x.1 * tail (s x.1) x.2)) (fun x => s x.1) y =
      pushLaw p s y * mass (tail y) / ∑ a, p a * mass (tail (s a)) := by
  simp only [pushLaw, prob, mass, ← sum_div, sum_filter, Fintype.sum_prod_type,
    ← Finset.mul_sum]
  congr 1
  rw [sum_mul]
  apply sum_congr rfl
  intro a _
  by_cases h : s a = y
  · simp [h, Finset.mul_sum]
  · simp [h]

theorem log_update (p z : A → ℝ) (a : A) :
    updated p z a * Real.log (updated p z a / p a) =
    updated p z a * Real.log (z a / ∑ x, p x * z x) := by
  by_cases ha : p a = 0
  · simp [updated,prob,ha]
  rw [show updated p z a / p a = z a / ∑ x, p x * z x by
    unfold updated prob mass
    rw [div_right_comm, mul_div_cancel_left₀ _ ha]]

theorem kl_update (p z : A → ℝ) (hz : ∀ a, 0 < z a) (h : 0 < ∑ a, p a * z a) :
    kl (updated p z) p =
      (∑ a, updated p z a * Real.log (z a)) - Real.log (∑ a, p a * z a) := by
  have n : ∑ a, updated p z a = 1 := by
    simp only [updated, prob, mass, ← sum_div]
    exact div_self h.ne'
  unfold kl
  simp_rw [log_update, Real.log_div (hz _).ne' h.ne', mul_sub, sum_sub_distrib,
    ← sum_mul, n, one_mul]

/-- No information about the prefix is lost in passing to the table
when the likelihood depends only on that table. -/
theorem table_information [Fintype S] (p : A → ℝ) (s : A → S) (z : S → ℝ) :
    kl (pushLaw (updated p (z ∘ s)) s) (pushLaw p s) = kl (updated p (z ∘ s)) p := by
  rw [push_updated]
  unfold kl
  simp_rw [log_update]
  rw [← push_updated, push_expect p s z, push_expect (updated p (z ∘ s)) s
    (fun y => Real.log (z y / ∑ a, p a * z (s a)))]
  rfl

/-- Proposition 15. Ω is the prior mass of a reachable activation table.
The loss passed to free is the total negative log likelihood mL. -/
theorem representation_cost [Nonempty B] (p : B → ℝ) (hp : ∀ b, 0 < p b)
    (L : B → ℝ) (m : ℕ) {β : ℝ} (hβ : 0 < β) (Ω : ℝ) (hΩ : 0 < Ω) :
    let q := updated p (fun b => Real.exp (-β * (m * L b)))
    β * (-Real.log (Ω * evidence p β (fun b => m * L b)) / β) =
      -Real.log Ω + kl q p + β * m * ∑ b, q b * L b := by
  intro q
  have h := evidence_pos hp β (fun b => m * L b)
  rw [mul_div_cancel₀ _ hβ.ne', Real.log_mul hΩ.ne' h.ne', kl_update p _
    (fun _ => Real.exp_pos _) h]
  unfold evidence
  simp_rw [Real.log_exp, mul_left_comm (q _) (-β), mul_left_comm (q _) (m:ℝ),
    ← Finset.mul_sum]
  ring

/-- Proposition 16, first identity, including unreachable tables of prior mass zero. -/
theorem free_balance [Fintype S] (p : A → ℝ) (s : A → S) (z : S → ℝ)
    (hz : ∀ y, 0 < z y) (h : 0 < ∑ a, p a * z (s a)) {β : ℝ} (hβ : 0 < β) :
    let post := pushLaw (updated p (z ∘ s)) s
    kl post (pushLaw p s) + β * (∑ y, post y * (-Real.log (z y) / β)) =
      β * (-Real.log (∑ a, p a * z (s a)) / β) := by
  intro post
  have he : 0 < ∑ y, pushLaw p s y * z y := by rw [push_expect]; exact h
  have e (y : S) : β * (post y * (-Real.log (z y) / β)) = -(post y * Real.log (z y)) := by
    rw [mul_left_comm, mul_div_cancel₀ _ hβ.ne', mul_neg]
  rw [Finset.mul_sum]
  simp_rw [e, Finset.sum_neg_distrib]
  unfold post
  rw [push_updated, kl_update _ _ hz he, push_expect p s z, mul_div_cancel₀ _ hβ.ne']
  ring

theorem kl_nonneg (q p : A → ℝ) (hq : ∀ a, 0 < q a) (hp : ∀ a, 0 < p a)
    (nq : ∑ a, q a = 1) (np : ∑ a, p a = 1) : 0 ≤ kl q p := by
  calc
    0 = ∑ a, (q a - p a) := by rw [sum_sub_distrib,nq,np,sub_self]
    _ ≤ _ := by
      apply sum_le_sum
      intro a _
      have h := mul_le_mul_of_nonneg_left
        (Real.log_le_sub_one_of_pos (div_pos (hp a) (hq a))) (hq a).le
      rw [← inv_div, Real.log_inv, mul_sub, inv_div, mul_div_cancel₀ _ (hq a).ne'] at h
      linarith

/-- Proposition 16, increment for a joint prefix law q(a) r(b|a). -/
theorem chain (q p : A → ℝ) (r : A → B → ℝ) (u : B → ℝ)
    (hq : ∀ a, 0 < q a) (hp : ∀ a, 0 < p a)
    (hr : ∀ a b, 0 < r a b) (hu : ∀ b, 0 < u b)
    (nr : ∀ a, ∑ b, r a b = 1) (nu : ∑ b, u b = 1) :
    kl (fun x : A × B => q x.1 * r x.1 x.2) (fun x => p x.1 * u x.2) - kl q p =
      ∑ a, q a * kl (r a) u ∧ 0 ≤ ∑ a, q a * kl (r a) u := by
  refine ⟨?_, sum_nonneg (fun a _ => mul_nonneg (hq a).le
    (kl_nonneg _ _ (hr a) hu (nr a) nu))⟩
  unfold kl
  rw [sub_eq_iff_eq_add, Fintype.sum_prod_type, ← sum_add_distrib]
  apply sum_congr rfl
  intro a _
  simp only [← div_mul_div_comm, Real.log_mul (div_pos (hq a) (hp a)).ne'
    (div_pos (hr a _) (hu _)).ne', mul_add, sum_add_distrib, ← sum_mul, ← Finset.mul_sum, nr]
  simp only [Finset.mul_sum, mul_assoc, mul_one]
  ring

/-- Move the cut over a layer with prior u and update step. The message z is
the remaining evidence. The previous message averages z over this layer. -/
theorem moving_cut [Fintype S] [Fintype T] [Nonempty A] [Nonempty B]
    (p : A → ℝ) (u : B → ℝ) (hp : ∀ a, 0 < p a) (hu : ∀ b, 0 < u b)
    (nu : ∑ b, u b = 1) (s : A → S) (step : S → B → T)
    (z : T → ℝ) (hz : ∀ y, 0 < z y) :
    let prev := fun y => ∑ b, u b * z (step y b)
    let next := fun x : A × B => step (s x.1) x.2
    let prior := fun x : A × B => p x.1 * u x.2
    let q := updated p (prev ∘ s)
    let r := fun a => updated u (z ∘ step (s a))
    let gain := kl (pushLaw (updated prior (z ∘ next)) next) (pushLaw prior next) -
      kl (pushLaw q s) (pushLaw p s)
    gain = ∑ a, q a * kl (r a) u ∧ 0 ≤ gain := by
  intro prev next prior q r gain
  have hprev (y : S) : 0 < prev y :=
    sum_pos (fun b _ => mul_pos (hu b) (hz _)) univ_nonempty
  have hn : 0 < ∑ a, p a * prev (s a) :=
    sum_pos (fun a _ => mul_pos (hp a) (hprev _)) univ_nonempty
  have hr (a : A) (b : B) : 0 < r a b :=
    div_pos (mul_pos (hu b) (hz _)) (hprev _)
  have hq (a : A) : 0 < q a := div_pos (mul_pos (hp a) (hprev _)) hn
  have nr (a : A) : ∑ b, r a b = 1 :=
    prob_sum (fun b => mul_pos (hu b) (hz _))
  have equal : updated prior (z ∘ next) = fun x : A × B => q x.1 * r x.1 x.2 := by
    have hn' : (∑ x, prior x * (z ∘ next) x) = ∑ a, p a * prev (s a) := by
      simp only [prior,next,prev,Function.comp_apply,Fintype.sum_prod_type,Finset.mul_sum,mul_assoc]
    funext x
    change prior x * z (next x) / (∑ x, prior x * (z ∘ next) x) =
      p x.1 * prev (s x.1) / (∑ a, p a * prev (s a)) *
      (u x.2 * z (next x) / prev (s x.1))
    rw [hn', div_mul_div_comm, mul_comm _ (prev (s x.1)), mul_assoc (prev (s x.1)),
      mul_comm _ (prev (s x.1))]
    have := (hprev (s x.1)).ne'
    unfold prior
    field_simp
    ring
  have e := chain q p r u hq hp hr hu nr nu
  have hg : gain = ∑ a, q a * kl (r a) u := by
    unfold gain
    rw [table_information, equal, show q = updated p (prev ∘ s) from rfl, table_information]
    exact e.1
  exact ⟨hg, hg.symm ▸ e.2⟩

end MBL.Blog
