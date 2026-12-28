import Mathlib.Data.Matrix.Rank
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.Tactic.Ring

/-! Propositions 6 and 7. Rank bounds with unrelated row and column types. -/
noncomputable section
namespace MBL.Scale
open Matrix
variable {A B Z H : Type} [Fintype B] [Fintype Z]

def rotate (θ : ℝ) (q : ℝ × ℝ) : ℝ × ℝ :=
  (Real.cos θ * q.1 - Real.sin θ * q.2, Real.sin θ * q.1 + Real.cos θ * q.2)

def pair (q k : ℝ × ℝ) := q.1 * k.1 + q.2 * k.2

theorem relative (q k : ℝ × ℝ) (ω i j : ℝ) :
    pair (rotate (ω*i) q) (rotate (ω*j) k) =
      pair q k * Real.cos (ω*(j-i)) + (q.2*k.1 - q.1*k.2) * Real.sin (ω*(j-i)) := by
  rw [mul_sub, Real.cos_sub, Real.sin_sub]
  unfold pair rotate
  ring

/-- Rows index fixed content pairs, columns arbitrary position pairs. -/
theorem rotary_rank (q k : A → Z → ℝ × ℝ) (ω : Z → ℝ) (i j : B → ℝ) :
    (Matrix.of fun a b => ∑ z, pair (rotate (ω z*i b) (q a z))
      (rotate (ω z*j b) (k a z))).rank ≤ 2 * Fintype.card Z := by
  let U : Matrix A (Z ⊕ Z) ℝ := of fun a => Sum.elim (fun z => pair (q a z) (k a z))
    (fun z => (q a z).2*(k a z).1 - (q a z).1*(k a z).2)
  let W : Matrix (Z ⊕ Z) B ℝ := of (Sum.elim
    (fun z b => Real.cos (ω z*(j b-i b))) (fun z b => Real.sin (ω z*(j b-i b))))
  have e : (Matrix.of fun a b => ∑ z, pair (rotate (ω z*i b) (q a z))
      (rotate (ω z*j b) (k a z))) = U * W := by
    ext a b
    simp [U,W,mul_apply,Fintype.sum_sum_type,relative,Finset.sum_add_distrib]
  rw [e]
  exact (rank_mul_le_left U W).trans (U.rank_le_card_width.trans (by simp [two_mul]))

section Separator
variable [DecidableEq Z] (p : Z → ℝ) (U : Matrix A Z ℝ) (W : Matrix B Z ℝ)

/-- The two columns at z are conditional means. This is the mixture of
conditional product moments given by independence across the cut. -/
def cross : Matrix A B ℝ := of fun a b => ∑ z, p z * U a z * W b z

def connected : Matrix A B ℝ := cross p U W - vecMulVec (U *ᵥ p) (W *ᵥ p)

omit [Fintype B] in
theorem cross_factor : cross p U W = U * diagonal p * Wᵀ := by
  ext a b
  simp [cross, mul_apply, diagonal_apply, mul_comm]

/- A finite conditional product law gives the required moment factorization. -/
omit [Fintype B] [DecidableEq Z] in
theorem mixture {X Y : Type} [Fintype X] [Fintype Y] (l : Z → X → ℝ) (r : Z → Y → ℝ)
    (f : A → X → ℝ) (g : B → Y → ℝ) (a : A) (b : B) :
    (∑ z, ∑ x, ∑ y, p z * l z x * r z y * f a x * g b y) =
      cross p (of fun i z => ∑ x, l z x * f i x)
        (of fun j z => ∑ y, r z y * g j y) a b := by
  simp only [cross, of_apply, Finset.mul_sum, Finset.sum_mul]
  apply Finset.sum_congr rfl
  intro z _
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => by ring

omit [Fintype B] in
theorem connected_factor :
    connected p U W = U * (diagonal p - vecMulVec p p) * Wᵀ := by
  rw [connected, cross_factor, Matrix.mul_sub, Matrix.sub_mul]
  congr 1
  ext a b
  simp only [vecMulVec_apply, mulVec, dotProduct, mul_apply, transpose_apply,
    Finset.mul_sum, Finset.sum_mul]
  apply Finset.sum_congr rfl
  intro z _
  apply Finset.sum_congr rfl
  intro y _
  ring

theorem centered_rank [Nonempty Z] (hp : ∑ z, p z = 1) :
    (diagonal p - vecMulVec p p).rank ≤ Fintype.card Z - 1 := by
  let L := (diagonal p - vecMulVec p p).mulVecLin
  have hk : (1 : Z → ℝ) ∈ LinearMap.ker L := by
    rw [LinearMap.mem_ker]
    change (diagonal p - vecMulVec p p) *ᵥ (1 : Z → ℝ) = 0
    funext i
    simp [mulVec_one, vecMulVec_apply, Finset.sum_sub_distrib, diagonal_apply, ← Finset.mul_sum, hp]
  have h : 0 < Module.finrank ℝ (LinearMap.ker L) :=
    Module.finrank_pos_iff_exists_ne_zero.mpr ⟨⟨1,hk⟩, fun e => one_ne_zero
      (congrArg Subtype.val e : (1 : Z → ℝ) = 0)⟩
  have e := L.finrank_range_add_finrank_ker
  rw [Module.finrank_pi] at e
  change Module.finrank ℝ (LinearMap.range L) ≤ _
  omega

theorem separator [Nonempty Z] (hp : ∑ z, p z = 1) :
    (cross p U W).rank ≤ Fintype.card Z ∧
      (connected p U W).rank ≤ Fintype.card Z - 1 := by
  rw [cross_factor, connected_factor]
  exact ⟨(rank_mul_le_left _ _).trans (rank_le_card_width _),
    (rank_mul_le_left _ _).trans ((rank_mul_le_right _ _).trans (centered_rank p hp))⟩

omit [DecidableEq Z] in
theorem centered_channel (u : B → ℝ) (hu : (W *ᵥ p) ⬝ᵥ u = 0) :
    cross p U W *ᵥ u = connected p U W *ᵥ u := by
  rw [connected, sub_mulVec]
  have e : vecMulVec (U *ᵥ p) (W *ᵥ p) *ᵥ u = 0 := by
    funext a
    simp only [mulVec, dotProduct, vecMulVec_apply, mul_assoc, ← Finset.mul_sum] at *
    simp [hu]
  rw [e, sub_zero]

theorem response_rank [Fintype A] [Nonempty Z] (hp : ∑ z, p z = 1) (L : Matrix H A ℝ) :
    (L * cross p U W).rank ≤ Fintype.card Z ∧
    (L * connected p U W).rank ≤ Fintype.card Z - 1 :=
  ⟨(rank_mul_le_right _ _).trans (separator p U W hp).1,
   (rank_mul_le_right _ _).trans (separator p U W hp).2⟩
end Separator
end MBL.Scale
