import MBL.Projection

/-! A cut explicitly factors each program into a prefix and suffix.
The suffix weight can include a prior and any positive likelihood depending
on the prefix only through the complete state table. -/
noncomputable section
namespace MBL
open scoped RealInnerProductSpace
variable {Ω Y : Type} [Fintype Ω] {w : Ω → ℝ} {F : Ω → Y}

structure Cut {Ω Y : Type} (w : Ω → ℝ) (F : Ω → Y) where
  A : Type
  B : Type
  S : Type
  fa : Fintype A
  fb : Fintype B
  join : A × B ≃ Ω
  state : A → S
  prior : A → ℝ
  tail : S → B → ℝ
  finish : S → B → Y
  positive : ∀ s, @mass B fb (tail s) ≠ 0
  weight : ∀ a b, w (join (a,b)) = prior a * tail (state a) b
  computes : ∀ a b, F (join (a,b)) = finish (state a) b

namespace Cut
variable (c : Cut w F)

def past (v : Ω) := (c.join.symm v).1
def table (v : Ω) := c.state (c.past v)
def predict (q : Y → ℝ) (s : c.S) :=
  @avg c.B c.fb (c.tail s) (fun b => q (c.finish s b))
def K (q : Y → ℝ) := energy w (observable w c.table) (q ∘ F)

theorem table_le : observable w c.table ≤ observable w c.past :=
  obs_le w c.state (fun _ => rfl)

theorem residual (q : Y → ℝ) (g : c.A → ℝ) :
    ∑ v, w v * (q (F v) - c.predict q (c.table v)) * g (c.past v) = 0 := by
  letI := c.fa
  letI := c.fb
  rw [← Equiv.sum_comp c.join, Fintype.sum_prod_type]
  apply Finset.sum_eq_zero
  intro a _
  have hc := centered_sum (c.positive (c.state a)) (fun b => q (c.finish (c.state a) b))
  simp only [table, past, Equiv.symm_apply_apply, c.weight, c.computes]
  simp only [center] at hc
  simp only [predict, mul_assoc, ← Finset.mul_sum, ← Finset.sum_mul]
  simp_rw [← mul_assoc, ← Finset.sum_mul]
  rw [hc, zero_mul, mul_zero]

/-- Full-table and prefix projection agree even for non-injective states. -/
theorem same_projection (hw : ∀ v, 0 ≤ w v) (q : Y → ℝ) :
    (orthogonalProjection (observable w c.table) (signal w (q ∘ F)) : Vec Ω) =
    (orthogonalProjection (observable w c.past) (signal w (q ∘ F)) : Vec Ω) := by
  let y := embed w ((fun s => c.predict q s - avg w (q ∘ F)) ∘ c.table)
  have hy : y ∈ observable w c.table := obs_mem w c.table _
  have ho (g : c.A → ℝ) :
      ⟪signal w (q ∘ F) - y, embed w (g ∘ c.past)⟫ = 0 := by
    unfold signal y
    rw [inner_sub_left, embed_inner hw, embed_inner hw, ← Finset.sum_sub_distrib]
    refine Eq.trans ?_ (c.residual q g)
    apply Finset.sum_congr rfl
    intro v _
    simp only [center, Function.comp_apply]
    ring
  exact (projection_test hy (fun g => ho (g ∘ c.state))).trans
    (projection_test (c.table_le hy) ho).symm

theorem suffices_for_output (hw : ∀ v, 0 ≤ w v) (q : Y → ℝ) :
    c.K q = energy w (observable w c.past) (q ∘ F) := by
  unfold K energy
  rw [← Submodule.norm_coe, c.same_projection hw q, Submodule.norm_coe]

theorem monotone (c' : Cut w F) (hw : ∀ v, 0 ≤ w v) (hm : 0 ≤ mass w)
    (π : c'.A → c.A) (nested : ∀ v, c.past v = π (c'.past v)) (q : Y → ℝ) :
    c.K q ≤ c'.K q := by
  rw [c.suffices_for_output hw q, c'.suffices_for_output hw q]
  exact energy_le hm (obs_le w π nested) _

theorem input_zero (hw : ∀ v, 0 ≤ w v) (hm : mass w ≠ 0)
    (s : c.S) (hs : ∀ v, c.table v = s) (q : Y → ℝ) : c.K q = 0 := by
  have hp : (orthogonalProjection (observable w c.table) (signal w (q ∘ F)) : Vec Ω) = 0 := by
    apply projection_test (Submodule.zero_mem _)
    intro g
    rw [sub_zero]
    unfold signal
    rw [embed_inner hw]
    simp_rw [Function.comp_apply, hs, ← Finset.sum_mul, centered_sum hm, zero_mul]
  unfold K energy
  rw [← Submodule.norm_coe, hp]
  simp

theorem output_exact (hw : ∀ v, 0 ≤ w v) (hm : mass w ≠ 0)
    (out : c.S → Y) (hout : ∀ v, F v = out (c.table v)) (q : Y → ℝ) :
    c.K q = cov w (q ∘ F) (q ∘ F) := by
  apply energy_exact hw hm
  have h : center w (q ∘ F) = (fun s => q (out s) - avg w (q ∘ F)) ∘ c.table := by
    funext v
    simp only [center, Function.comp_apply, hout v]
  unfold signal
  rw [h]
  exact obs_mem _ _ _
end Cut

/-- A depth path uses times 0,...,L. Entries after L have no constraints. -/
structure Clock (w : Ω → ℝ) (F : Ω → Y) (L : ℕ) where
  cut : ℕ → Cut w F
  start : ∃ s, ∀ v, (cut 0).table v = s
  step : ∀ i < L, ∃ π : (cut (i+1)).A → (cut i).A,
    ∀ v, (cut i).past v = π ((cut (i+1)).past v)
  stop : ∃ out : (cut L).S → Y, ∀ v, F v = out ((cut L).table v)

namespace Clock
variable {L : ℕ} (c : Clock w F L)

def increment (q : Y → ℝ) (i : ℕ) := (c.cut (i+1)).K q - (c.cut i).K q

theorem decomposition (hw : ∀ v, 0 ≤ w v) (hm : 0 < mass w) (q : Y → ℝ) :
    (∀ i < L, 0 ≤ c.increment q i) ∧
    (∑ i ∈ Finset.range L, c.increment q i) = cov w (q ∘ F) (q ∘ F) := by
  constructor
  · intro i hi
    obtain ⟨π,hπ⟩ := c.step i hi
    exact sub_nonneg.mpr ((c.cut i).monotone _ hw hm.le π hπ q)
  · obtain ⟨s,hs⟩ := c.start
    obtain ⟨out,ho⟩ := c.stop
    rw [show c.increment q = fun i => (c.cut (i+1)).K q - (c.cut i).K q from rfl,
        Finset.sum_range_sub (fun i => (c.cut i).K q),
        (c.cut 0).input_zero hw hm.ne' s hs, (c.cut L).output_exact hw hm.ne' out ho, sub_zero]
end Clock
end MBL
