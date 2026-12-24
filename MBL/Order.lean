import MBL.Clocked

/-! Interaction-order truncation uses Walsh masks on an entire binary table.
The coordinates may include many examples. The constant mode is included. -/
noncomputable section
namespace MBL
open scoped RealInnerProductSpace
variable {Ω : Type} [Fintype Ω] {s n : ℕ} {w : Ω → ℝ}

def order (a : Cube s) := (Finset.univ.filter fun i => a i ≠ 0).card

theorem order_le (a : Cube s) : order a ≤ s := by
  simpa using (Finset.card_filter_le Finset.univ (fun i => a i ≠ 0))

def modes (w : Ω → ℝ) (S : Ω → Cube s) (r : ℕ) : Space Ω :=
  Submodule.span ℝ {v | ∃ a : Cube s, order a ≤ r ∧ v = embed w (χ a ∘ S)}

def truncated (w : Ω → ℝ) (S : Ω → Cube s) (r : ℕ) (f : Ω → ℝ) :=
  energy w (modes w S r) f

theorem modes_le (w : Ω → ℝ) (S : Ω → Cube s) {i j : ℕ} (h : i ≤ j) :
    modes w S i ≤ modes w S j := by
  apply Submodule.span_mono
  rintro _ ⟨a,ha,rfl⟩
  exact ⟨a,ha.trans h,rfl⟩

theorem modes_obs (w : Ω → ℝ) (S : Ω → Cube s) (r : ℕ) :
    modes w S r ≤ observable w S := by
  apply Submodule.span_le.mpr
  rintro _ ⟨a,_,rfl⟩
  exact obs_mem w S (χ a)

theorem mode_mem (w : Ω → ℝ) (S : Ω → Cube s) {a : Cube s} {r : ℕ}
    (h : order a ≤ r) : embed w (χ a ∘ S) ∈ modes w S r :=
  Submodule.subset_span ⟨a,h,rfl⟩

omit [Fintype Ω] in
theorem embed_expansion (w : Ω → ℝ) (S : Ω → Cube s) (g : Cube s → ℝ) :
    embed w (g ∘ S) = ∑ a, coeff g a • embed w (χ a ∘ S) := by
  apply PiLp.ext
  intro v
  let p := PiLp.projₗ 2 (𝕜 := ℝ) (fun _ : Ω => ℝ) v
  change _ = p (∑ a, coeff g a • embed w (χ a ∘ S))
  rw [map_sum]
  simp_rw [map_smul, smul_eq_mul]
  change √(w v) * g (S v) = ∑ a, coeff g a * (√(w v) * χ a (S v))
  conv_lhs => rw [← reconstruct g (S v)]
  unfold synth
  rw [Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro a _
  ring

theorem modes_complete (w : Ω → ℝ) (S : Ω → Cube s) :
    modes w S s = observable w S := by
  apply le_antisymm (modes_obs w S s)
  apply Submodule.span_le.mpr
  rintro _ ⟨g,rfl⟩
  change embed w (g ∘ S) ∈ modes w S s
  rw [embed_expansion]
  exact Submodule.sum_mem _ (fun a _ => Submodule.smul_mem _ _ (mode_mem w S (order_le a)))

theorem truncation_bounds (hm : 0 ≤ mass w) (S : Ω → Cube s) (f : Ω → ℝ)
    {i j : ℕ} (h : i ≤ j) :
    0 ≤ truncated w S i f ∧ truncated w S i f ≤ truncated w S j f ∧
    truncated w S j f ≤ energy w (observable w S) f ∧
    truncated w S s f = energy w (observable w S) f :=
  ⟨div_nonneg (sq_nonneg _) hm, energy_le hm (modes_le w S h) f,
    energy_le hm (modes_obs w S j) f, by unfold truncated; rw [modes_complete]⟩

/-- Trace over a specified family of output observables. -/
def captured {ι : Type} [Fintype ι] (w : Ω → ℝ) (S : Ω → Cube s)
    (f : ι → Ω → ℝ) (r : ℕ) := ∑ i, truncated w S r (f i)

theorem captured_mono {ι : Type} [Fintype ι] (hm : 0 ≤ mass w) (S : Ω → Cube s)
    (f : ι → Ω → ℝ) : Monotone (captured w S f) :=
  fun _ _ h => Finset.sum_le_sum (fun i _ => energy_le hm (modes_le w S h) (f i))

def uniform (_v : Cube n) : ℝ := 1

theorem uniform_m (n : ℕ) : mass (@uniform n) = (Fintype.card (Cube n) : ℝ) := by
  simp [mass, uniform]

theorem parity_center {a : Cube n} (ha : a ≠ 0) : center uniform (χ a) = χ a := by
  funext v
  simp [center, avg, uniform, chi_cancel ha]

/-- Under independent fair bits no lower-order mode explains any parity signal. -/
theorem parity_gap {a : Cube n} {r : ℕ} (hr : r < order a) :
    truncated uniform id r (χ a) = 0 ∧ truncated uniform id n (χ a) = 1 := by
  have ha : a ≠ 0 := by rintro rfl; simp [order] at hr
  have hw : ∀ v : Cube n, 0 ≤ uniform v := fun v => zero_le_one
  have hm : mass (@uniform n) ≠ 0 := by rw [uniform_m]; positivity
  have hsig : signal uniform (χ a) = embed uniform (χ a) := by
    rw [signal, parity_center ha]
  constructor
  · have ho : (orthogonalProjection (modes uniform id r) (signal uniform (χ a)) :
        Vec (Cube n)) = 0 := by
      apply eq_orthogonalProjection_of_mem_of_inner_eq_zero (Submodule.zero_mem _)
      rw [sub_zero, hsig]
      intro z hz
      induction hz using Submodule.span_induction with
      | mem x hx =>
        obtain ⟨b,hb,rfl⟩ := hx
        have hne : a ≠ b := fun h => by subst b; omega
        rw [embed_inner hw]
        simpa only [uniform, one_mul, Function.comp_apply, id_eq, if_neg hne] using chi_orth a b
      | zero => simp
      | add x y _ _ hx hy => rw [inner_add_right,hx,hy,add_zero]
      | smul t x _ hx => rw [real_inner_smul_right,hx,mul_zero]
    unfold truncated energy
    rw [← Submodule.norm_coe, ho]
    simp
  · have mem : signal uniform (χ a) ∈ modes uniform id n := by
      rw [hsig]
      exact mode_mem uniform id (order_le a)
    rw [truncated, energy_exact hw hm mem, ← signal_cov hw hm, hsig, embed_inner hw]
    simp only [uniform, one_mul, chi_orth, if_true]
    rw [uniform_m]
    exact div_self (by positivity)

end MBL
