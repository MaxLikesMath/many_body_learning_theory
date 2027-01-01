import MBL.Scale.Cost

/-! Finite exchange laws. Take Ω to be two replicas, p their joint prior
and E the sum of their energies. More generally any prior-preserving
involution works. All observable expectations use normalized weights. -/
noncomputable section
namespace MBL.Exchange
open Finset Scale
variable {Ω : Type} [Fintype Ω] (p E : Ω → ℝ) (t : ℝ)

def law := prob (fun v => p v * Real.exp (-t * E v))

def gap (s : Equiv.Perm Ω) (v : Ω) := E (s v) - E v

def tv (q : Ω → ℝ) (s : Equiv.Perm Ω) := (∑ v, |q v - q (s v)|) / 2

def vote (d : ℝ) : ℝ := if 0 < d then 1 else if d < 0 then -1 else 0

theorem odds (s : Equiv.Perm Ω) (inv : ∀ v, p (s v) = p v) (v : Ω) :
    law p E t v = law p E t (s v) * Real.exp (t * gap E s v) := by
  simp only [law, prob, gap]
  rw [inv, div_mul_eq_mul_div, mul_assoc, ← Real.exp_add]
  rw [show -t * E (s v) + t * (E (s v) - E v) = -t * E v by ring]

theorem mean_gap [Nonempty Ω] (hp : ∀ v, 0 < p v) (s : Equiv.Perm Ω)
    (inv : ∀ v, p (s v) = p v) :
    kl (law p E t) (law p E t ∘ s) = t * ∑ v, law p E t v * gap E s v := by
  have pos (v : Ω) : 0 < p v * Real.exp (-t * E v) := mul_pos (hp v) (Real.exp_pos _)
  unfold kl
  rw [Finset.mul_sum]
  apply sum_congr rfl
  intro v _
  have h : law p E t (s v) ≠ 0 := (div_pos (pos (s v)) (massPositive pos)).ne'
  have r : law p E t v / law p E t (s v) = Real.exp (t * gap E s v) :=
    (div_eq_iff h).mpr ((odds p E t s inv v).trans (mul_comm _ _))
  rw [Function.comp_apply, r, Real.log_exp, mul_left_comm]

private theorem vote_neg (x : ℝ) : vote (-x) = -vote x := by
  unfold vote
  split_ifs <;> linarith

theorem margin [Nonempty Ω] (hp : ∀ v, 0 < p v) (ht : 0 < t)
    (s : Equiv.Perm Ω) (inv : ∀ v, p (s v) = p v) (twice : ∀ v, s (s v) = v) :
    ∑ v, law p E t v * vote (gap E s v) = tv (law p E t) s := by
  let q := law p E t
  have pos (v : Ω) : 0 < p v * Real.exp (-t * E v) := mul_pos (hp v) (Real.exp_pos _)
  have point (v : Ω) :
      q v * vote (gap E s v) + q (s v) * vote (gap E s (s v)) =
      |q v - q (s v)| := by
    have h : 0 < q (s v) := div_pos (pos _) (massPositive pos)
    have r : q v = q (s v) * Real.exp (t * gap E s v) := odds p E t s inv v
    rw [show gap E s (s v) = -gap E s v by simp [gap, twice], vote_neg]
    rcases lt_trichotomy 0 (gap E s v) with a|a|a
    · have b := mul_le_mul_of_nonneg_left (Real.one_le_exp (mul_nonneg ht.le a.le)) h.le
      rw [mul_one, ← r] at b
      rw [abs_of_nonneg (sub_nonneg.mpr b)]
      simp [vote, a, sub_eq_add_neg]
    · rw [← a, mul_zero, Real.exp_zero, mul_one] at r
      simp [r, ← a, vote]
    · have b := mul_le_mul_of_nonneg_left (Real.exp_le_one_iff.mpr
        (mul_nonpos_of_nonneg_of_nonpos ht.le a.le)) h.le
      rw [mul_one, ← r] at b
      rw [abs_of_nonpos (sub_nonpos.mpr b)]
      simp [vote, a, not_lt_of_ge a.le]
      ring
  have h := Finset.sum_congr (s₁ := univ) rfl (fun v _ => point v)
  rw [sum_add_distrib, Equiv.sum_comp s (fun v => q v * vote (gap E s v))] at h
  unfold tv
  change (∑ v, q v * vote (gap E s v)) = (∑ v, |q v - q (s v)|) / 2
  rw [← h]
  ring

theorem triangle (q : Ω → ℝ) (s r : Equiv.Perm Ω) :
    tv q (s.trans r) ≤ tv q s + tv q r := by
  unfold tv
  rw [← add_div, ← Equiv.sum_comp s (fun v => |q v - q (r v)|), ← sum_add_distrib]
  exact div_le_div_of_nonneg_right
    (sum_le_sum fun v _ => abs_sub_le (q v) (q (s v)) (q (r (s v)))) (by norm_num)

end MBL.Exchange
