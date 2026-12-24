import MBL.Interpreter

/-! Forbidden responses for a finite Walsh Hamiltonian with uniform base measure. -/
noncomputable section
namespace MBL
variable {n : ℕ}

/-- Distance ≤ k, expressed without an infinity sentinel. -/
def Reach (E : Finset (Cube n)) (k : ℕ) (a : Cube n) : Prop :=
  ∃ l : List (Cube n), l.length ≤ k ∧ (∀ e ∈ l, e ∈ E) ∧ l.sum = a
def Generated (E : Finset (Cube n)) (a : Cube n) := ∃ k, Reach E k a

variable {E : Finset (Cube n)} {a b : Cube n} {i j : ℕ}

theorem reach_zero (E : Finset (Cube n)) (k : ℕ) : Reach E k 0 :=
  ⟨[], by simp, by simp, rfl⟩

theorem Reach.add (ha : Reach E i a) (hb : Reach E j b) : Reach E (i+j) (a+b) := by
  obtain ⟨s,hs,es,rfl⟩ := ha
  obtain ⟨t,ht,et,rfl⟩ := hb
  refine ⟨s++t, by simp; omega, ?_, by simp⟩
  intro e h
  exact (List.mem_append.mp h).elim (es e) (et e)

theorem Reach.shift {e : Cube n} (h : Reach E i (a+e)) (he : e ∈ E) :
    Reach E (i+1) a := by
  have hh : Reach E 1 e := ⟨[e], by simp, by simpa, by simp⟩
  simpa [add_assoc, xor_self] using h.add hh

def H (E : Finset (Cube n)) (J : Cube n → ℝ) (v : Cube n) :=
  ∑ e ∈ E, J e * χ e v
def gibbs (E : Finset (Cube n)) (J : Cube n → ℝ) (t : ℝ) (v : Cube n) :=
  Real.exp (t * (-H E J v))
def raw (E : Finset (Cube n)) (J : Cube n → ℝ) (a : Cube n) (t : ℝ) :=
  ∑ v, gibbs E J t v * χ a v

theorem mass_pos (E : Finset (Cube n)) (J : Cube n → ℝ) (t : ℝ) :
    0 < mass (gibbs E J t) :=
  Finset.sum_pos (fun _ _ => Real.exp_pos _) Finset.univ_nonempty

theorem raw_zero (E : Finset (Cube n)) (J : Cube n → ℝ) (a : Cube n) :
    raw E J a 0 = ∑ v, χ a v := by simp [raw, gibbs]

theorem raw_forbidden (J : Cube n → ℝ) (t : ℝ) (ha : ¬Generated E a) :
    raw E J a t = 0 := by
  suffices ∀ S ⊆ E, ∀ b, ¬Generated E b → raw S J b t = 0 from
    this E (Finset.Subset.refl E) a ha
  intro S
  induction S using Finset.induction_on with
  | empty =>
    intro _ b hb
    have hne : b ≠ 0 := fun h => hb ⟨0, h.symm ▸ reach_zero E 0⟩
    simpa [raw, gibbs, H] using chi_cancel hne
  | @insert e S he ih =>
    intro hs b hb
    have heE : e ∈ E := hs (Finset.mem_insert_self _ _)
    have hS : S ⊆ E := fun x hx => hs (Finset.mem_insert_of_mem hx)
    have hbe : ¬Generated E (b+e) := by
      rintro ⟨k,hk⟩
      exact hb ⟨k+1, hk.shift heE⟩
    let p := Real.exp (t * (-J e))
    let q := Real.exp (t * J e)
    have eq : raw (insert e S) J b t =
        (p+q)/2 * raw S J b t + (p-q)/2 * raw S J (b+e) t := by
      unfold raw
      rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
      apply Finset.sum_congr rfl
      intro v _
      unfold gibbs H p q
      rw [Finset.sum_insert he, neg_add, mul_add, Real.exp_add, chi_add]
      rcases chi_sign e v with h|h <;> rw [h] <;> simp <;> ring
    rw [eq, ih hS b hb, ih hS (b+e) hbe]
    ring

def moment (E : Finset (Cube n)) (J : Cube n → ℝ) (a : Cube n) (t : ℝ) :=
  raw E J a t / mass (gibbs E J t)

theorem cov_moments (E : Finset (Cube n)) (J : Cube n → ℝ) (a b : Cube n) (t : ℝ) :
    C (gibbs E J t) a b = moment E J (a+b) t - moment E J a t * moment E J b t := by
  unfold C cov
  simp_rw [← chi_add]
  rfl

theorem selection (J : Cube n → ℝ) (t : ℝ) (h : ¬Generated E (a+b)) :
    C (gibbs E J t) a b = 0 := by
  rw [cov_moments]
  unfold moment
  rw [raw_forbidden J t h]
  by_cases ha : Generated E a
  · have hb : ¬Generated E b := by
      rintro ⟨j,hj⟩
      obtain ⟨i,hi⟩ := ha
      exact h ⟨i+j,hi.add hj⟩
    simp [raw_forbidden J t hb]
  · simp [raw_forbidden J t ha]

def Separated (P : Cube n → Prop) (r q : Cube n → ℝ) :=
  ∀ a b, r a ≠ 0 → q b ≠ 0 → ¬ P (a+b)

theorem no_transfer (J : Cube n → ℝ) (t : ℝ) {r q : Cube n → ℝ}
    (h : Separated (Generated E) r q) : contract (gibbs E J t) r q = 0 := by
  apply Finset.sum_eq_zero
  intro a _
  apply Finset.sum_eq_zero
  intro b _
  by_cases ha : r a = 0
  · simp [ha]
  by_cases hb : q b = 0
  · simp [hb]
  rw [selection J t (h a b ha hb), mul_zero]

theorem no_response {d s : ℕ} (J : Cube n → ℝ) (t : ℝ)
    (S : Cube n → Cube d → Cube s) (γ : Cube s) (k l : Cube d)
    (U : Cube n → Cube d → ℝ)
    (h : Separated (Generated E) (T S γ k) (G U l)) :
    HasDerivAt (fun x => avg (tilt (gibbs E J t) (output U l) x) (stateMode S γ k)) 0 0 := by
  have hd := susceptibility _ (mass_pos E J t).ne' S γ k l U
  rwa [no_transfer J t h] at hd
end MBL
