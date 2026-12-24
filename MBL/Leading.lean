import MBL.Distance

/-! An exact order test that accounts for cancellations, including the
disconnected contribution. The recursion uses only the finite interaction
list and its couplings. No sum over program configurations is needed. -/
noncomputable section
namespace MBL
open scoped ContDiff
variable {k : ℕ} {f g : ℝ → ℝ}

/-- At the first possible order only the constant term of the second
factor contributes. -/
theorem jet_lead (hf : Smooth f) (hg : Smooth g)
    (h : ∀ i < k, iteratedDeriv i f 0 = 0) :
    iteratedDeriv k (fun t => f t * g t) 0 = iteratedDeriv k f 0 * g 0 := by
  induction k generalizing f g with
  | zero => simp
  | succ k ih =>
    have e : deriv (fun x => f x * g x) =
        fun x => deriv f x * g x + f x * deriv g x :=
      funext fun x => ((diffD hf x).hasDerivAt.mul (diffD hg x).hasDerivAt).deriv
    have z : iteratedDeriv k (fun x => f x * deriv g x) 0 = 0 :=
      jet_mul hf (smoothD hg) (fun i j hij => Or.inl (h i (by omega)))
    rw [iteratedDeriv_succ', e, jet_add ((smoothD hf).mul hg) (hf.mul (smoothD hg)),
        z, add_zero, iteratedDeriv_succ']
    exact ih (smoothD hf) hg (fun i hi => by rw [← iteratedDeriv_succ']; exact h _ (by omega))

theorem jet_scale (c : ℝ) (hf : Smooth f) (k : ℕ) :
    iteratedDeriv k (fun t => c * f t) 0 = c * iteratedDeriv k f 0 := by
  induction k generalizing f with
  | zero => simp
  | succ k ih =>
    have e : deriv (fun x => c * f x) = fun x => c * deriv f x :=
      funext fun x => ((diffD hf x).hasDerivAt.const_mul c).deriv
    rw [iteratedDeriv_succ', e, ih (smoothD hf), iteratedDeriv_succ']

theorem jet_total {ι : Type} {S : Finset ι} {u : ι → ℝ → ℝ}
    (hs : ∀ a ∈ S, Smooth (u a)) (k : ℕ) :
    iteratedDeriv k (fun x => ∑ a ∈ S, u a x) 0 =
    ∑ a ∈ S, iteratedDeriv k (u a) 0 := by
  classical
  induction S using Finset.induction_on with
  | empty =>
    rw [Finset.sum_empty]
    exact jet_sum (by simp) (by simp)
  | @insert a S ha ih =>
    have sm := fun b (hb : b ∈ S) => hs b (Finset.mem_insert_of_mem hb)
    simp_rw [Finset.sum_insert ha]
    rw [jet_add (hs a (Finset.mem_insert_self _ _)) (ContDiff.sum sm), ih sm]

variable {n : ℕ} (E : Finset (Cube n)) (J : Cube n → ℝ)

/-- At each step, add one Hamiltonian mask to either of two replicas.
The initial factor is the square of the count of all programs. -/
def walks : ℕ → Cube n → Cube n → ℝ
  | 0, a, b => if a = 0 ∧ b = 0 then (Fintype.card (Cube n) : ℝ)^2 else 0
  | k+1, a, b => ∑ e ∈ E, (-J e) *
      (walks k (a+e) b + walks k a (b+e))

def pairRaw (a b : Cube n) (t : ℝ) := raw E J a t * raw E J b t
theorem pair_smooth (a b : Cube n) : Smooth (pairRaw E J a b) :=
  (raw_smooth _ _ _).mul (raw_smooth _ _ _)

theorem pair_deriv (a b : Cube n) :
    deriv (pairRaw E J a b) = fun t => ∑ e ∈ E, (-J e) *
      (pairRaw E J (a+e) b t + pairRaw E J a (b+e) t) := by
  funext t
  unfold pairRaw
  rw [((diffD (raw_smooth E J a) t).hasDerivAt.mul
      (diffD (raw_smooth E J b) t).hasDerivAt).deriv, raw_deriv, raw_deriv,
      Finset.sum_mul, Finset.mul_sum, ← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro e _
  ring

theorem walks_correct (k : ℕ) (a b : Cube n) :
    iteratedDeriv k (pairRaw E J a b) 0 = walks E J k a b := by
  induction k generalizing a b with
  | zero =>
    rw [iteratedDeriv_zero, pairRaw, raw_zero, raw_zero, walks]
    by_cases ha : a = 0
    · by_cases hb : b = 0
      · simp [ha,hb,sq]
      · simp [hb,chi_cancel hb]
    · simp [ha,chi_cancel ha]
  | succ k ih =>
    rw [iteratedDeriv_succ', pair_deriv, walks]
    let u := fun e t => -J e * (pairRaw E J (a+e) b t + pairRaw E J a (b+e) t)
    have hs : ∀ e ∈ E, Smooth (u e) := fun e _ =>
      contDiff_const.mul ((pair_smooth E J _ _).add (pair_smooth E J _ _))
    rw [jet_total hs]
    apply Finset.sum_congr rfl
    intro e _
    unfold u
    rw [jet_scale _ ((pair_smooth E J _ _).add (pair_smooth E J _ _)),
      jet_add (pair_smooth E J _ _) (pair_smooth E J _ _), ih, ih]

def connected (k : ℕ) (a b : Cube n) :=
  walks E J k (a+b) 0 - walks E J k a b

theorem connected_correct (k : ℕ) (a b : Cube n) :
    iteratedDeriv k (fun t => C (gibbs E J t) a b * pairRaw E J 0 0 t) 0 =
    connected E J k a b := by
  have eq : (fun t => C (gibbs E J t) a b * pairRaw E J 0 0 t) =
      fun t => pairRaw E J (a+b) 0 t + (-1) * pairRaw E J a b t := by
    funext t
    have h := (mass_pos E J t).ne'
    have hr : raw E J 0 t = mass (gibbs E J t) := by simp [raw, mass]
    rw [cov_moments]
    unfold moment pairRaw
    rw [hr]
    field_simp
    ring
  rw [eq, jet_add (pair_smooth E J _ _) (contDiff_const.mul (pair_smooth E J _ _)),
    jet_scale _ (pair_smooth E J _ _), walks_correct, walks_correct, connected]
  ring

theorem covariance_smooth (a b : Cube n) : Smooth (fun t => C (gibbs E J t) a b) := by
  simp_rw [cov_moments]
  exact (moment_smooth E J _).sub ((moment_smooth E J _).mul (moment_smooth E J _))

theorem leading_derivative (a b : Cube n) (k : ℕ)
    (h : ∀ i < k, connected E J i a b = 0) :
    iteratedDeriv k (fun t => C (gibbs E J t) a b) 0 =
      connected E J k a b / (Fintype.card (Cube n) : ℝ)^2 := by
  induction k using Nat.strong_induction_on with
  | h k ih =>
    have hz : ∀ i < k, iteratedDeriv i (fun t => C (gibbs E J t) a b) 0 = 0 := by
      intro i hi
      rw [ih i hi (fun j hj => h j (lt_trans hj hi)), h i hi, zero_div]
    have hp : pairRaw E J 0 0 0 = (Fintype.card (Cube n) : ℝ)^2 := by
      simpa [walks] using walks_correct E J 0 0 0
    rw [eq_div_iff (by positivity), ← connected_correct,
      jet_lead (covariance_smooth E J a b) (pair_smooth E J 0 0) hz, hp]
end MBL
