import MBL.FiniteBasis

/-! A concrete basis for every positive finite reference probability.
A Householder reflection sends the distinguished coordinate to √μ.
This is a fallback basis, independent of any chosen neighborhood geometry. -/
noncomputable section
namespace MBL.Orbital
variable {X : Type} [Fintype X] [DecidableEq X]

private def δ (i j : X) : ℝ := if i=j then 1 else 0
private def u (μ : X → ℝ) (o i : X) := δ o i + √(μ i)
private def d (μ : X → ℝ) (o : X) := 1 + √(μ o)

private theorem u_sq (μ : X → ℝ) (o : X) (hp : ∀ i, 0 < μ i)
    (hn : ∑ i, μ i = 1) : (∑ i, u μ o i * u μ o i) = 2 * d μ o := by
  have e (i : X) : u μ o i * u μ o i =
      μ i + (if o=i then 1 + 2*√(μ i) else 0) := by
    unfold u δ
    split <;> nlinarith [Real.sq_sqrt (hp i).le]
  simp_rw [e, Finset.sum_add_distrib, hn, Fintype.sum_ite_eq]
  unfold d
  ring

private theorem reflect_orth (μ : X → ℝ) (o : X) (hp : ∀ i, 0 < μ i)
    (hn : ∑ i, μ i = 1) (a b : X) :
    (∑ i, (u μ o a / d μ o * u μ o i - δ a i) *
      (u μ o b / d μ o * u μ o i - δ b i)) = δ a b := by
  let A := u μ o a / d μ o
  let B := u μ o b / d μ o
  have e (i : X) : (A*u μ o i - δ a i)*(B*u μ o i - δ b i) =
      A * B * (u μ o i * u μ o i) - δ a i * (B*u μ o i) -
      δ b i * (A*u μ o i) + δ a i * δ b i := by ring
  have pick (j : X) (f : X → ℝ) : ∑ i, δ j i * f i = f j := by
    simp [δ, ite_mul]
  change (∑ i, (A*u μ o i - δ a i)*(B*u μ o i - δ b i)) = δ a b
  simp_rw [e, Finset.sum_add_distrib, Finset.sum_sub_distrib]
  rw [← Finset.mul_sum, u_sq μ o hp hn, pick a, pick b, pick a]
  have hd : 0 < d μ o := by unfold d; positivity
  have hs : δ b a = δ a b := by simp only [δ, eq_comm]
  rw [hs]
  unfold A B
  field_simp
  ring

/-- A user may instead supply any orthonormal family containing the
constant mode, for instance eigenfunctions of a reversible generator. -/
def ofProbability (μ : X → ℝ) (o : X) (hp : ∀ i, 0 < μ i)
    (hn : ∑ i, μ i = 1) : Orbital X X where
  labels := Equiv.refl _
  μ := μ
  pos := hp
  unit := o
  φ := fun a i => (u μ o a / d μ o * u μ o i - δ a i) / √(μ i)
  constant := by
    intro i
    have hd : 0 < d μ o := by unfold d; positivity
    dsimp only
    rw [show u μ o o = d μ o by simp [u,δ,d], div_self hd.ne', one_mul]
    unfold u
    rw [add_sub_cancel_left, div_self (Real.sqrt_pos.mpr (hp i)).ne']
  orth := by
    intro a b
    refine Eq.trans ?_ (reflect_orth μ o hp hn a b)
    apply Finset.sum_congr rfl
    intro i _
    have h : 0 < √(μ i) := Real.sqrt_pos.mpr (hp i)
    have cancel (p q : ℝ) : μ i * (p / √(μ i)) * (q / √(μ i)) = p*q := by
      field_simp
      nlinarith [congrArg (fun x : ℝ => p*q*x) (Real.sq_sqrt (hp i).le)]
    exact cancel _ _

/-- The previous library's Walsh basis with the uniform reference law. -/
def walsh (n : ℕ) : Orbital (Cube n) (Cube n) where
  labels := Equiv.refl _
  μ := fun _ => (Fintype.card (Cube n) : ℝ)⁻¹
  pos := fun _ => by positivity
  φ := χ
  unit := 0
  constant := chi_zero
  orth := by
    intro a b
    simp_rw [mul_assoc, ← Finset.mul_sum, chi_orth]
    split
    · exact inv_mul_cancel₀ (by positivity)
    · exact mul_zero _

theorem walsh_tensor {n : ℕ} (a b c : Cube n) :
    (walsh n).tensor a b c = if a+b = c then 1 else 0 := by
  have ho := (walsh n).orth (a+b) c
  simp only [tensor, walsh, chi_add, mul_assoc] at ho ⊢
  exact ho
end MBL.Orbital
