import MBL.Scale.Source
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Deriv

/-! The paired-reader example after Proposition 12. The only input is the
vector of cross moments m. Uniform baseline weights require equal self-energies. -/
noncomputable section
namespace MBL.Scale
variable {J : Type} [Fintype J] (m : J → ℝ) (a t : ℝ)

def readers (ε : ℝ) : J ⊕ J → ℝ := Sum.elim
  (fun j => Real.exp (t*a*m j*ε)) (fun j => Real.exp (-(t*a*m j*ε)))

def meanRead (j : J) (ε : ℝ) :=
  a * Real.sinh (t*a*m j*ε) / ∑ k, Real.cosh (t*a*m k*ε)

theorem reader_mass (ε : ℝ) :
    mass (readers m a t ε) = 2 * ∑ k, Real.cosh (t*a*m k*ε) := by
  simp only [mass, readers, Fintype.sum_sum_type, Sum.elim_inl, Sum.elim_inr, Real.cosh_eq,
    ← Finset.sum_add_distrib, Finset.mul_sum]
  exact Finset.sum_congr rfl fun _ _ => by ring

theorem reader_mean (j : J) (ε : ℝ) :
    a * (prob (readers m a t ε) (.inl j) - prob (readers m a t ε) (.inr j)) =
      meanRead m a t j ε := by
  rw [prob, prob, reader_mass, meanRead, Real.sinh_eq]
  simp only [readers, Sum.elim_inl, Sum.elim_inr, div_eq_mul_inv, mul_inv_rev]
  ring

theorem reader_derivative (j : J) :
    HasDerivAt (meanRead m a t j) (t*a^2 / Fintype.card J * m j) 0 := by
  letI : Nonempty J := ⟨j⟩
  have hn : (Fintype.card J : ℝ) ≠ 0 := by positivity
  have hd (k : J) : HasDerivAt (fun ε : ℝ => t*a*m k*ε) (t*a*m k) 0 := by
    simpa using (hasDerivAt_id' (0:ℝ)).const_mul (t*a*m k)
  have num := ((hd j).sinh).const_mul a
  have den : HasDerivAt (fun ε => ∑ k, Real.cosh (t*a*m k*ε))
      (∑ k, Real.sinh (t*a*m k*0) * (t*a*m k)) 0 :=
    HasDerivAt.sum (fun k _ => (hd k).cosh)
  have h := num.div den (by simp [hn])
  convert h using 1
  simp
  field_simp
  ring

theorem reader_energy (S : Finset J) :
    (∑ j ∈ S, (deriv (meanRead m a t j) 0)^2) =
    (t^2*a^4 / (Fintype.card J : ℝ)^2) * ∑ j ∈ S, m j ^ 2 := by
  rw [Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro j _
  rw [(reader_derivative m a t j).deriv]
  ring

theorem reader_bound [Nonempty J] (hm : ∀ j, |m j| ≤ 1) :
    (∑ j, (deriv (meanRead m a t j) 0)^2) ≤ t^2*a^4 / Fintype.card J := by
  have h : ∑ j, m j ^ 2 ≤ (Fintype.card J : ℝ) := by
    have h' := Finset.sum_le_sum (s := Finset.univ) (fun j _ =>
      pow_le_pow_left₀ (abs_nonneg _) (hm j) 2)
    simpa only [sq_abs, one_pow, Finset.sum_const, Finset.card_univ, nsmul_eq_mul, mul_one] using h'
  rw [reader_energy]
  refine (mul_le_mul_of_nonneg_left h (by positivity :
    0 ≤ t^2*a^4 / (Fintype.card J : ℝ)^2)).trans_eq ?_
  have : (Fintype.card J : ℝ) ≠ 0 := by positivity
  field_simp
  ring

end MBL.Scale
