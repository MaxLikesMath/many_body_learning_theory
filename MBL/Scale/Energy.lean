import MBL.Scale.Source
import MBL.FiniteOrder
import Mathlib.Analysis.SumIntegralComparisons
import Mathlib.Analysis.SpecialFunctions.Integrals

/-! Propositions 9 and 14. We sum over occupied shells only. Ranks are
zero-based internally, so the envelope at index n uses (n+1)^(-p). -/
noncomputable section
namespace MBL.Scale
open scoped RealInnerProductSpace
open Finset
variable {X K : Type} [Fintype X] [Fintype K] [DecidableEq K] (D : Orbital X K)

def density (P : X → ℝ) (x : X) := P x / D.μ x

omit [Fintype K] in
theorem density_coef (P : X → ℝ) : D.coef (density D P) = moment D P := by
  funext i
  apply sum_congr rfl
  intro x _
  unfold density
  have h := (D.pos x).ne'
  field_simp
  ring

theorem parseval (f : X → ℝ) : ‖embed D.μ f‖ ^ 2 = ∑ i, (D.coef f i)^2 := by
  rw [← real_inner_self_eq_norm_sq, embed_inner (fun x => (D.pos x).le)]
  have h : ∑ x, D.μ x * D.expand (D.coef f) x * f x = ∑ i, (D.coef f i)^2 := by
    simp only [Orbital.expand, mul_pow, sq, Finset.mul_sum, Finset.sum_mul]
    rw [sum_comm]
    apply sum_congr rfl
    intro i _
    conv_rhs => rhs; unfold Orbital.coef
    rw [Finset.mul_sum]
    exact sum_congr rfl fun _ _ => by ring
  rwa [D.reconstruct] at h

def truncate (P : X → ℝ) (keep : Finset K) :=
  D.expand fun i => if i ∈ keep then moment D P i else 0

theorem discarded (P : X → ℝ) (keep : Finset K) :
    ‖embed D.μ (density D P - truncate D P keep)‖ ^ 2 =
      ∑ i ∈ univ \ keep, (moment D P i)^2 := by
  have sub (f g : X → ℝ) : D.coef (f-g) = D.coef f - D.coef g := by
    funext i
    simp [Orbital.coef, mul_sub, sum_sub_distrib]
  rw [parseval, sub, density_coef, truncate, D.recover, show univ \ keep = univ.filter (fun i => i ∉ keep) by ext; simp, sum_filter]
  apply sum_congr rfl
  intro i _
  by_cases h : i ∈ keep <;> simp [h]

def shell (P : X → ℝ) (S : Finset K) (bin : K → ℕ × ℕ) (b : ℕ × ℕ) :=
  ∑ i ∈ S.filter (fun i => bin i = b), (moment D P i)^2

/-- Specialize order to interactionOrder and scale to the dyadic index of
the support diameter. The identity works for any such binning. -/
theorem order_scale (P : X → ℝ) (hp : ∑ x, P x = 1) (order scale : K → ℕ) :
    let S := univ.erase D.unit
    let higher := S.filter (fun i => order i ≠ 1)
    let bin := fun i => (order i, scale i)
    ‖embed D.μ (density D P - 1)‖ ^ 2 =
      (∑ i ∈ S.filter (fun i => order i = 1), (moment D P i)^2) +
      ∑ b ∈ higher.image bin, shell D P higher bin b := by
  intro S higher bin
  have e : truncate D P {D.unit} = 1 := by
    funext x
    simp [truncate, Orbital.expand, moment, D.constant, hp]
  rw [← e, discarded, show (univ \ {D.unit}) = S by ext; simp [S]]
  have hs : ∑ b ∈ higher.image bin, shell D P higher bin b =
      ∑ i ∈ higher, (moment D P i)^2 := sum_image' _ (fun _ _ => rfl)
  rw [hs]
  exact (sum_filter_add_sum_filter_not S (fun i => order i = 1) _).symm

theorem power_tail {p : ℝ} (hp : 1/2 < p) {q n : ℕ} (hq : 0 < q) (hn : q ≤ n) :
    ∑ i ∈ Ico q n, ((↑(i+1) : ℝ) ^ (-2*p)) ≤
      (q : ℝ) ^ (1-2*p) / (2*p-1) := by
  have hq' : (0:ℝ) < q := by exact_mod_cast hq
  have hn' : (q:ℝ) ≤ n := by exact_mod_cast hn
  have h : AntitoneOn (fun x : ℝ => x ^ (-2*p)) (Set.Icc (q:ℝ) n) :=
    fun _ hx _ _ hxy => Real.rpow_le_rpow_of_nonpos (hq'.trans_le hx.1) hxy (by linarith)
  refine (h.sum_le_integral_Ico hn).trans ?_
  rw [integral_rpow (Or.inr ⟨by linarith, by
    rw [Set.uIcc_of_le hn']
    exact fun hz => (not_le.mpr hq') hz.1⟩), show -2*p+1 = -(2*p-1) by ring,
    div_neg, ← neg_div, neg_sub, show -(2*p-1) = 1-2*p by ring]
  exact div_le_div_of_nonneg_right (sub_le_self _ (Real.rpow_nonneg (by positivity) _))
    (by linarith)

/-- A bound on the squared L² error, so the posterior estimate needs no square roots.
Only discarded coefficients need to satisfy the envelope. -/
theorem ranked_tail (P : X → ℝ) (keep : Finset K) (idx : K → ℕ)
    {A p : ℝ} (hp : 1/2 < p) {q n : ℕ} (hq : 0 < q) (hn : q ≤ n)
    (hi : Set.InjOn idx ↑(univ \ keep : Finset K))
    (hr : ∀ i ∈ univ \ keep, idx i ∈ Ico q n)
    (hb : ∀ i ∈ univ \ keep, |moment D P i| ≤ A * ((↑(idx i+1) : ℝ) ^ (-p))) :
    ‖embed D.μ (density D P - truncate D P keep)‖ ^ 2 ≤
      A^2 * ((q:ℝ) ^ (1-2*p) / (2*p-1)) := by
  rw [discarded]
  let f := fun j : ℕ => ((↑(j+1) : ℝ) ^ (-2*p))
  calc
    _ ≤ A^2 * ∑ j ∈ (univ \ keep).image idx, f j := by
      rw [sum_image hi, Finset.mul_sum]
      apply sum_le_sum
      intro i h
      have e := pow_le_pow_left₀ (abs_nonneg _) (hb i h) 2
      rw [sq_abs, mul_pow, ← Real.rpow_mul_natCast (by positivity),
        show -p * ((2:ℕ):ℝ) = -2*p by push_cast; ring] at e
      exact e
    _ ≤ A^2 * ∑ j ∈ Ico q n, f j := by
      apply mul_le_mul_of_nonneg_left _ (sq_nonneg A)
      apply sum_le_sum_of_subset_of_nonneg
      · intro j hj
        obtain ⟨i,hi',rfl⟩ := mem_image.mp hj
        exact hr i hi'
      · intro j _ _
        unfold f
        positivity
    _ ≤ _ := mul_le_mul_of_nonneg_left (power_tail hp hq hn) (sq_nonneg _)

theorem tail_norm {err A p : ℝ} {q : ℕ} (hq : 0 < q) (hp : 1/2 < p) (ha : 0 ≤ A)
    (h : err^2 ≤ A^2 * ((q:ℝ) ^ (1-2*p) / (2*p-1))) :
    err ≤ A / √(2*p-1) * (q:ℝ) ^ (1/2-p) := by
  have hpos : 0 < 2*p-1 := by linarith
  have e : (A / √(2*p-1) * (q:ℝ) ^ (1/2-p))^2 =
      A^2 * ((q:ℝ) ^ (1-2*p) / (2*p-1)) := by
    rw [mul_pow, div_pow, Real.sq_sqrt hpos.le, ← Real.rpow_mul_natCast (by positivity),
      show (1/2-p)*((2:ℕ):ℝ) = 1-2*p by push_cast; ring]
    ring
  rw [← e] at h
  exact le_of_sq_le_sq h (by positivity)

end MBL.Scale
