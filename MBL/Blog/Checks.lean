import MBL.Blog.Tables
import MBL.Blog.Information
import MBL.Scale.Reader

/-! End-to-end identities for the constant column, complete output labels,
coarsening a rule, and paired readers. -/
noncomputable section
namespace MBL.Blog
open Scale Finset
open scoped Matrix
variable {V I X K H J : Type} [Fintype V] [Fintype I] [DecidableEq I]
    [Fintype X] [Fintype K] [DecidableEq K]
    (B : Orbital V I) (D : Orbital X K)

theorem reference_cov (f g : V → ℝ) :
    cov B.μ f g = ∑ a ∈ univ.erase B.unit, B.coef f a * B.coef g a := by
  have e : (∑ v, B.μ v * (f v * g v)) = ∑ a, B.coef f a * B.coef g a := by
    conv_lhs => rw [← B.reconstruct f]
    simp only [Orbital.expand, Finset.mul_sum, Finset.sum_mul]
    rw [sum_comm]
    apply sum_congr rfl
    intro a _
    conv_rhs => rhs; unfold Orbital.coef
    rw [Finset.mul_sum]
    exact sum_congr rfl fun _ _ => by ring
  have c (u : V → ℝ) : B.coef u B.unit = ∑ v, B.μ v * u v := by
    simp [Orbital.coef, B.constant]
  rw [cov, avg, avg, avg, show mass B.μ = 1 from B.normalized, div_one, div_one, div_one, e,
    ← add_sum_erase _ _ (mem_univ B.unit), c, c]
  ring

/-- The full output code identifies a function on all inputs. -/
theorem same_code (g : V → X → ℝ) (u v : V) :
    (B.G D g *ᵥ fun a => B.φ a u) = (B.G D g *ᵥ fun a => B.φ a v) ↔ g u = g v := by
  rw [output_readout, output_readout]
  exact ⟨fun h => by simpa using congrArg D.expand h, fun h => congrArg D.coef h⟩

/-- The fiber in Part 6, Proposition 13 uses the full Part 5 code.
The label type K → ℝ is infinite in general, but has a finite image. -/
theorem computation_law [DecidableEq (K → ℝ)] (ρ : V → ℝ) (t : ℝ) (P f : X → ℝ)
    (A : ℝ → ℝ) (g : V → X → ℝ) (c : K → ℝ) :
    let code := fun v => B.G D g *ᵥ (fun a => B.φ a v)
    pushLaw (prob (weights ρ t P f A g)) code c =
      pushLaw ρ code c * Real.exp (-t * loss P f A (D.expand c)) /
        evidence ρ t (fun v => loss P f A (g v)) := by
  intro code
  have e (v : V) : D.expand (code v) = g v := by
    unfold code
    rw [output_readout,D.reconstruct]
  simpa only [Function.comp_def,e,weights] using
    output_posterior ρ code (fun r => loss P f A (D.expand r)) t c

theorem coarse_weights {ρ : V → ℝ} (hρ : ∀ v, 0 < ρ v) (P : X → ℝ)
    (hP : ∀ x, 0 ≤ P x) (g : V → X → ℝ) (A : ℝ → ℝ) (v₀ : V)
    {t : ℝ} (ht : t ≠ 0) (q : X → H) :
    (∀ f m : X → ℝ, (orthogonalProjection (observable P q) (embed P f) : Vec X) = embed P m →
      prob (weights ρ t P f A g) = prob (weights ρ t P m A g)) ↔
    ∀ v, ∃ u : H → ℝ, embed P (u ∘ q) = embed P (g v - g v₀) := by
  have hw (v : V) : 0 < weights ρ t P 0 A g v := mul_pos (hρ v) (Real.exp_pos _)
  simp_rw [← observable_iff]
  rw [← coarse_iff hw P g v₀ ht]
  constructor
  · intro h f
    obtain ⟨u,hu⟩ := (observable_iff P q _).mp
      (orthogonalProjection (observable P q) (embed P f)).property
    have e := h f (u ∘ q) hu.symm
    rw [weight_projection _ _ _ f hP, weight_projection _ _ _ (u ∘ q) hP, hu] at e
    exact e
  · intro h f m hm
    rw [weight_projection _ _ _ f hP, weight_projection _ _ _ m hP, ← hm]
    exact h f

section Reader
variable [Fintype J]

def paired (a : ℝ) (u : J → X → ℝ) : J ⊕ J → X → ℝ :=
  Sum.elim (fun j x => a*u j x) (fun j x => -a*u j x)

/-- A common baseline is the precise extra assumption behind the paired
reader example. Evenness alone need not equalize different sites. -/
theorem paired_law (P f : X → ℝ) (u : J → X → ℝ) (A : ℝ → ℝ)
    (a t ε : ℝ) (ρ : J ⊕ J → ℝ) (b : ℝ) (hb : b ≠ 0)
    (h : ∀ v, weights ρ t P 0 A (paired a u) v = b) :
    prob (weights ρ t P (fun x => ε * f x) A (paired a u)) =
      prob (readers (fun j => ∑ x, P x * f x * u j x) a t ε) := by
  let m := fun j => ∑ x, P x * f x * u j x
  have e := weight_change ρ t P 0 f A (paired a u) ε
  simp only [Pi.zero_apply, zero_add] at e
  have r (v : J ⊕ J) : weights ρ t P (fun x => ε * f x) A (paired a u) v =
      readers m a t ε v * b := by
    rw [e, tilt, h, mul_comm b]
    cases v <;> simp only [readers, paired, Sum.elim_inl, Sum.elim_inr, m]
    · congr 2
      simp only [Finset.mul_sum,Finset.sum_mul]
      exact sum_congr rfl fun _ _ => by ring
    · congr 2
      simp only [Finset.mul_sum,Finset.sum_mul,← sum_neg_distrib]
      exact sum_congr rfl fun _ _ => by ring
  funext v
  simp only [prob, mass, r, ← sum_mul]
  exact mul_div_mul_right _ _ hb
end Reader

end MBL.Blog
