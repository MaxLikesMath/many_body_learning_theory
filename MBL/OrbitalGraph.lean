import MBL.OperatorFlow

/-! Graph distance on the actual support of the Hamiltonian matrix.
The relation "at most k" includes length zero and handles disconnected pairs. -/
noncomputable section
namespace MBL
variable {I : Type} {L : Matrix I I ℝ} {a b c : I} {i j k : ℕ}

inductive Within (L : Matrix I I ℝ) : ℕ → I → I → Prop
  | stay (k : ℕ) (a : I) : Within L k a a
  | step {a b c : I} {k : ℕ} : L a b ≠ 0 → Within L k b c → Within L (k+1) a c

theorem Within.relax (p : Within L i a b) (h : i ≤ j) : Within L j a b := by
  induction p generalizing j with
  | stay => exact .stay _ _
  | step he _ ih =>
    cases j with
    | zero => omega
    | succ m => exact .step he (ih (by omega))

theorem Within.append (p : Within L i a b) (q : Within L j b c) : Within L (i+j) a c := by
  induction p with
  | stay => exact q.relax (by omega)
  | @step x y z k he _ ih =>
    rw [show k+1+j = k+j+1 by omega]
    exact .step he (ih q)

theorem Within.reverse (p : Within L i a b) (hs : ∀ x y, L x y = L y x) :
    Within L i b a := by
  induction p with
  | stay => exact .stay _ _
  | step he _ ih =>
    exact ih.append (.step (by rw [hs]; exact he) (.stay 0 _))

def Linked (L : Matrix I I ℝ) (a b : I) := ∃ k, Within L k a b

theorem Linked.trans (p : Linked L a b) (q : Linked L b c) : Linked L a c := by
  obtain ⟨i,pi⟩ := p
  obtain ⟨j,pj⟩ := q
  exact ⟨i+j,pi.append pj⟩

variable [Fintype I] [DecidableEq I]

theorem power_zero (h : ¬Within L k a b) : (L^k) a b = 0 := by
  induction k generalizing a with
  | zero =>
    rw [pow_zero, Matrix.one_apply, if_neg]
    rintro rfl
    exact h (.stay _ _)
  | succ k ih =>
    rw [pow_succ', Matrix.mul_apply]
    apply Finset.sum_eq_zero
    intro m _
    by_cases he : L a m = 0
    · rw [he, zero_mul]
    · rw [ih (a := m) (fun p => h (.step he p)), mul_zero]

section Norm
attribute [local instance] Matrix.linftyOpNormedRing Matrix.linftyOpNormedAlgebra

theorem exp_zero_of_disconnected (h : ¬Linked L a b) (t : ℝ) :
    NormedSpace.exp ℝ (t • L) a b = 0 := by
  let e := Matrix.entryLinearMap ℝ ℝ a b
  have hc : Continuous e := continuous_id.matrix_elem a b
  have ht := (NormedSpace.exp_series_hasSum_exp' (𝕂 := ℝ) (t • L)).map e hc
  have hz : (fun k : ℕ => e (((k.factorial : ℝ)⁻¹) • (t • L)^k)) = fun _ => 0 := by
    funext k
    have h0 := power_zero (L := L) (a := a) (b := b) (k := k) (fun p => h ⟨k,p⟩)
    rw [smul_pow, map_smul, map_smul]
    change _ • _ • (L^k) a b = (0 : ℝ)
    rw [h0, smul_zero, smul_zero]
  exact ht.unique (by change HasSum (fun k : ℕ => e (((k.factorial : ℝ)⁻¹) • (t • L)^k)) 0
                      rw [hz]; exact hasSum_zero)
end Norm

namespace Orbital
variable {X : Type} [Fintype X] (B : Orbital X I) (h : X → ℝ)

theorem selection_rule (t : ℝ) (sep : ¬ Linked (B.op h) a b) :
    B.covariance (B.weight h t) a b = 0 := by
  have z {x y : I} (p : ¬ Linked (B.op h) x y) : B.Q h t x y = 0 :=
    exp_zero_of_disconnected p (-t)
  rw [covariance_entry, z sep]
  by_cases p : Linked (B.op h) a B.unit
  · have q : ¬Linked (B.op h) B.unit b := fun hb => sep (p.trans hb)
    simp [z q]
  · simp [z p]

theorem Q_distance (sep : ¬Within (B.op h) k a b) :
    iteratedDeriv k (fun t => B.Q h t a b) 0 = 0 := by
  rw [Q_at_zero, power_zero sep, mul_zero]

theorem covariance_distance (sep : ¬Within (B.op h) k a b) :
    iteratedDeriv k (fun t => B.covariance (B.weight h t) a b) 0 = 0 := by
  have hi := B.invZ_smooth h
  have hs := B.Q_smooth h
  have hz : iteratedDeriv k (fun t => B.Q h t a b * (B.Q h t B.unit B.unit)⁻¹) 0 = 0 := by
    apply jet_mul (hs a b) hi
    intro i j hij
    exact Or.inl (B.Q_distance h (fun p => sep (p.relax (by omega))))
  have ha := hs a B.unit
  have hb := hs B.unit b
  have hp : iteratedDeriv k (fun t => B.Q h t a B.unit * B.Q h t B.unit b *
      ((B.Q h t B.unit B.unit)⁻¹)^2) 0 = 0 := by
    apply jet_mul (ha.mul hb) (hi.pow 2)
    intro m l hml
    left
    apply jet_mul ha hb
    intro i j hij
    by_cases p : Within (B.op h) i a B.unit
    · right
      exact B.Q_distance h (fun q => sep ((p.append q).relax (by omega)))
    · exact Or.inl (B.Q_distance h p)
  simp_rw [covariance_entry, div_eq_mul_inv, ← inv_pow,
    show ∀ x y : ℝ, x - y = x + (-1)*y from fun x y => by ring]
  have sm := (ha.mul hb).mul (hi.pow 2)
  rw [jet_add ((hs a b).mul hi) (contDiff_const.mul sm), hz, jet_const (-1) sm hp, add_zero]
end Orbital
end MBL
