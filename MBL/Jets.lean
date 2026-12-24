import Mathlib.Analysis.Calculus.IteratedDeriv.Lemmas
import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Tactic.Linarith

/-! Finite-order zero tests for smooth functions of one real variable. -/
noncomputable section
namespace MBL
open scoped ContDiff
abbrev Smooth (f : ℝ → ℝ) := ContDiff ℝ ∞ f
variable {f g : ℝ → ℝ} {k : ℕ}

theorem smoothD (h : Smooth f) : Smooth (deriv f) :=
  (contDiff_infty_iff_deriv.mp h).2

theorem diffD (h : Smooth f) (x : ℝ) : DifferentiableAt ℝ f x :=
  (contDiff_infty_iff_deriv.mp h).1 x

theorem jet_add (hf : Smooth f) (hg : Smooth g) (k : ℕ) :
    iteratedDeriv k (fun x => f x + g x) 0 =
      iteratedDeriv k f 0 + iteratedDeriv k g 0 := by
  induction k generalizing f g with
  | zero => simp
  | succ k ih =>
    have e : deriv (fun x => f x + g x) = fun x => deriv f x + deriv g x :=
      funext fun x => ((diffD hf x).hasDerivAt.add (diffD hg x).hasDerivAt).deriv
    rw [iteratedDeriv_succ', e, ih (smoothD hf) (smoothD hg),
      iteratedDeriv_succ', iteratedDeriv_succ']

theorem jet_mul (hf : Smooth f) (hg : Smooth g)
    (h : ∀ i j : ℕ, i+j = k → iteratedDeriv i f 0 = 0 ∨ iteratedDeriv j g 0 = 0) :
    iteratedDeriv k (fun x => f x * g x) 0 = 0 := by
  induction k generalizing f g with
  | zero => simpa [mul_eq_zero] using h 0 0 rfl
  | succ k ih =>
    have e : deriv (fun x => f x * g x) =
        fun x => deriv f x * g x + f x * deriv g x :=
      funext fun x => ((diffD hf x).hasDerivAt.mul (diffD hg x).hasDerivAt).deriv
    rw [iteratedDeriv_succ', e, jet_add ((smoothD hf).mul hg) (hf.mul (smoothD hg))]
    have u := ih (smoothD hf) hg (fun i j hij => by
      simpa only [iteratedDeriv_succ'] using h (i+1) j (by omega))
    have v := ih hf (smoothD hg) (fun i j hij => by
      simpa only [iteratedDeriv_succ'] using h i (j+1) (by omega))
    exact (congrArg₂ (· + ·) u v).trans (add_zero _)

theorem jet_const (c : ℝ) (hf : Smooth f) (h : iteratedDeriv k f 0 = 0) :
    iteratedDeriv k (fun x => c * f x) 0 = 0 := by
  induction k generalizing f with
  | zero => simp_all
  | succ k ih =>
    have e : deriv (fun x => c * f x) = fun x => c * deriv f x :=
      funext fun x => ((diffD hf x).hasDerivAt.const_mul c).deriv
    rw [iteratedDeriv_succ', e]
    rw [iteratedDeriv_succ'] at h
    exact ih (smoothD hf) h

theorem jet_sum {ι : Type} {S : Finset ι} {u : ι → ℝ → ℝ}
    (hs : ∀ a ∈ S, Smooth (u a))
    (hz : ∀ a ∈ S, iteratedDeriv k (u a) 0 = 0) :
    iteratedDeriv k (fun x => ∑ a ∈ S, u a x) 0 = 0 := by
  classical
  induction S using Finset.induction_on with
  | empty =>
    simp only [Finset.sum_empty]
    clear hs hz
    induction k with
    | zero => simp
    | succ k ih =>
      rw [iteratedDeriv_succ']
      simpa using ih
  | @insert a S ha ih =>
    have sm := fun b (hb : b ∈ S) => hs b (Finset.mem_insert_of_mem hb)
    have z := fun b (hb : b ∈ S) => hz b (Finset.mem_insert_of_mem hb)
    simp_rw [Finset.sum_insert ha]
    rw [jet_add (hs a (Finset.mem_insert_self _ _)) (ContDiff.sum sm),
        hz a (Finset.mem_insert_self _ _), ih sm z, add_zero]
end MBL
