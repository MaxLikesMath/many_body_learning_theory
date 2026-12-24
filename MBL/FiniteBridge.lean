import MBL.FiniteOrder
import MBL.OrbitalExistence
import MBL.Selection

/-! The Gram normal equations with arbitrary tables and the precise link
to the binary library. -/
noncomputable section
namespace MBL.Orbital
open scoped RealInnerProductSpace Matrix
variable {X I : Type} [Fintype X] [Fintype I] [DecidableEq I] (B : Orbital X I)
variable {Y P : Type} [Fintype Y] [Fintype P] [DecidableEq P] (A : Orbital Y P)

def tableT (S : X → Y) : Matrix P I ℝ := Matrix.of fun a => B.coef (A.φ a ∘ S)

omit [Fintype I] in
theorem table_readout (S : X → Y) (p : P → ℝ) :
    B.coef (A.expand p ∘ S) = (B.tableT A S)ᵀ *ᵥ p := by
  funext a
  simp only [tableT, Matrix.mulVec, Matrix.dotProduct, Matrix.transpose_apply, Matrix.of_apply,
    coef, Function.comp_apply, expand, Finset.mul_sum, Finset.sum_mul]
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro k _
  apply Finset.sum_congr rfl
  intro v _
  ring

theorem signal_test {w : X → ℝ} (hw : ∀ v, 0 ≤ w v) (hm : mass w ≠ 0)
    (f g : X → ℝ) :
    ⟪signal w f, embed w g⟫ / mass w = B.bilinear w (B.coef f) (B.coef g) := by
  rw [← B.push, ← signal_cov hw hm]
  unfold signal
  rw [embed_inner hw, embed_inner hw]
  simp_rw [show ∀ v, w v * center w f v * center w g v =
    w v * center w f v * g v - w v * center w f v * avg w g from
      fun v => by simp only [center, mul_sub]]
  rw [Finset.sum_sub_distrib, ← Finset.sum_mul _ _ (avg w g), centered_sum hm, zero_mul, sub_zero]

theorem normal_equations {w : X → ℝ} (hw : ∀ v, 0 ≤ w v) (hm : mass w ≠ 0)
    (S : X → Y) (f : X → ℝ) (p : P → ℝ)
    (normal : ∀ a, B.bilinear w (B.coef f) (B.tableT A S a) =
      B.bilinear w ((B.tableT A S)ᵀ *ᵥ p) (B.tableT A S a)) :
    energy w (observable w S) f = B.bilinear w (B.coef f) ((B.tableT A S)ᵀ *ᵥ p) := by
  let g := A.expand p ∘ S
  have hg : B.coef g = (B.tableT A S)ᵀ *ᵥ p := B.table_readout A S p
  have mem : signal w g ∈ observable w S :=
    obs_mem w S (fun s => A.expand p s - avg w g)
  have orth : ∀ y ∈ observable w S, ⟪signal w f - signal w g,y⟫ = 0 := by
    rw [← A.complete (fun _ => 0) w S (fun _ => le_rfl)]
    intro y hy
    induction hy using Submodule.span_induction with
    | mem x hx =>
      obtain ⟨a,_,rfl⟩ := hx
      rw [inner_sub_left, sub_eq_zero]
      apply (div_left_inj' hm).mp
      rw [B.signal_test hw hm, B.signal_test hw hm, hg]
      exact normal a
    | zero => simp
    | add x y _ _ hx hy => rw [inner_add_right,hx,hy,add_zero]
    | smul t x _ hx => rw [real_inner_smul_right,hx,mul_zero]
  have hp := eq_orthogonalProjection_of_mem_of_inner_eq_zero mem orth
  have he := orth _ mem
  rw [inner_sub_left, sub_eq_zero, real_inner_self_eq_norm_sq] at he
  unfold energy
  rw [← Submodule.norm_coe, hp, ← he, signal_cov hw hm, B.push, hg]

section Walsh
variable {n : ℕ}

theorem walsh_coef (f : Cube n → ℝ) : (walsh n).coef f = MBL.coeff f := by
  funext a
  simp only [coef, walsh, MBL.coeff, Finset.sum_div]
  apply Finset.sum_congr rfl
  intro v _
  ring

theorem walsh_operator (h : Cube n → ℝ) (a b : Cube n) :
    (walsh n).op h a b = MBL.coeff h (a+b) := by
  rw [← walsh_coef]
  simp only [op, Matrix.of_apply, coef, walsh, chi_add, mul_assoc]

theorem walsh_support (J : Cube n → ℝ) (a b : Cube n) :
    (walsh n).hamiltonian J a b = J (a+b) := by
  rw [assembled, walsh_operator, ← walsh_coef, recover]

theorem walsh_hamiltonian (E : Finset (Cube n)) (J : Cube n → ℝ) :
    (walsh n).expand (fun a => if a ∈ E then J a else 0) = MBL.H E J := by
  funext v
  simp [expand, walsh, ite_mul, ← Finset.sum_filter, H]

theorem scaled_average (w f : X → ℝ) {c : ℝ} (hc : c ≠ 0) :
    avg (fun x => c * w x) f = avg w f := by
  simp only [avg, mass, mul_assoc, ← Finset.mul_sum]
  exact mul_div_mul_left _ _ hc

theorem walsh_posterior (E : Finset (Cube n)) (J : Cube n → ℝ) (t : ℝ) (a b : Cube n) :
    (walsh n).covariance ((walsh n).weight (MBL.H E J) t) a b =
      MBL.C (MBL.gibbs E J t) a b := by
  have he : (walsh n).weight (MBL.H E J) t =
      fun v => (Fintype.card (Cube n) : ℝ)⁻¹ * MBL.gibbs E J t v := by
    funext v
    simp only [weight, walsh, gibbs, neg_mul, mul_neg]
  have hc : (Fintype.card (Cube n) : ℝ)⁻¹ ≠ 0 := by positivity
  rw [he]
  simp only [covariance, Matrix.of_apply, MBL.C, cov, scaled_average _ _ hc, walsh]
end Walsh
end MBL.Orbital
