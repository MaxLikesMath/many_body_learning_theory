import MBL.FiniteResponse
import MBL.Leading

/-! A two-row recurrence. Taking 2×2 minors removes the disconnected term
before the propagation step. The initial conditions use only Kronecker deltas. -/
noncomputable section
namespace MBL.Orbital
open scoped ContDiff
variable {X I : Type} [Fintype X] [Fintype I] [DecidableEq I]

def minors (L : Matrix I I ℝ) : ℕ → I → I → I → I → ℝ
  | 0, a, b, i, j =>
      (1 : Matrix I I ℝ) a i * (1 : Matrix I I ℝ) b j -
      (1 : Matrix I I ℝ) a j * (1 : Matrix I I ℝ) b i
  | k+1, a, b, i, j =>
      ∑ c, ((-L a c) * minors L k c b i j + (-L b c) * minors L k a c i j)

variable (B : Orbital X I) (h : X → ℝ)
def minorQ (a b i j : I) (t : ℝ) :=
  B.Q h t a i * B.Q h t b j - B.Q h t a j * B.Q h t b i

theorem minor_smooth (a b i j : I) : Smooth (B.minorQ h a b i j) :=
  ((B.Q_smooth h a i).mul (B.Q_smooth h b j)).sub
    ((B.Q_smooth h a j).mul (B.Q_smooth h b i))

theorem minor_deriv (a b i j : I) :
    deriv (B.minorQ h a b i j) = fun t => ∑ c,
      ((-B.op h a c) * B.minorQ h c b i j t + (-B.op h b c) * B.minorQ h a c i j t) := by
  funext t
  have hd := ((B.Q_flow h a i t).mul (B.Q_flow h b j t)).sub
    ((B.Q_flow h a j t).mul (B.Q_flow h b i t))
  unfold minorQ
  rw [hd.deriv]
  simp only [Matrix.mul_apply, ← Finset.sum_neg_distrib, Finset.sum_mul,
    Finset.mul_sum, ← Finset.sum_add_distrib, ← Finset.sum_sub_distrib]
  apply Finset.sum_congr rfl
  intro c _
  ring

theorem minors_correct (k : ℕ) (a b i j : I) :
    iteratedDeriv k (B.minorQ h a b i j) 0 = minors (B.op h) k a b i j := by
  induction k generalizing a b with
  | zero => rw [iteratedDeriv_zero, minorQ, Q_zero, minors]
  | succ k ih =>
    rw [iteratedDeriv_succ', minor_deriv, minors]
    let u := fun c t => -B.op h a c * B.minorQ h c b i j t +
      -B.op h b c * B.minorQ h a c i j t
    have sl (c : I) : Smooth (fun t => -B.op h a c * B.minorQ h c b i j t) :=
      contDiff_const.mul (B.minor_smooth h _ _ _ _)
    have sr (c : I) : Smooth (fun t => -B.op h b c * B.minorQ h a c i j t) :=
      contDiff_const.mul (B.minor_smooth h _ _ _ _)
    rw [jet_total (u := u) (fun c _ => (sl c).add (sr c))]
    apply Finset.sum_congr rfl
    intro c _
    unfold u
    rw [jet_add (sl c) (sr c), jet_scale _ (B.minor_smooth h _ _ _ _),
      jet_scale _ (B.minor_smooth h _ _ _ _), ih, ih]

def normSq (t : ℝ) := B.Q h t B.unit B.unit ^ 2

theorem normSq_smooth : Smooth (B.normSq h) := (B.Q_smooth h _ _).pow 2

theorem numerator (a b : I) (t : ℝ) :
    B.covariance (B.weight h t) a b * B.normSq h t =
    B.minorQ h a B.unit b B.unit t := by
  rw [covariance_entry, normSq, minorQ]
  have hn : B.Q h t B.unit B.unit ≠ 0 := by rw [Q_partition]; exact (B.Z_pos h t).ne'
  field_simp
  ring

/-- Division by the squared partition function does not change the first
surviving derivative, because the base measure has mass one. -/
theorem first_normalized {f : ℝ → ℝ} {d : ℕ → ℝ} (hf : Smooth f)
    (hd : ∀ k, iteratedDeriv k (fun t => f t * B.normSq h t) 0 = d k)
    (k : ℕ) (hz : ∀ i < k, d i = 0) : iteratedDeriv k f 0 = d k := by
  induction k using Nat.strong_induction_on with
  | h k ih =>
    have h0 : ∀ i < k, iteratedDeriv i f 0 = 0 := by
      intro i hi
      rw [ih i hi (fun j hj => hz j (lt_trans hj hi)), hz i hi]
    have hn : B.normSq h 0 = 1 := by simp [normSq, Q_zero]
    rw [← hd, jet_lead hf (B.normSq_smooth h) h0, hn, mul_one]

theorem covariance_lead (a b : I) (k : ℕ)
    (hz : ∀ m < k, minors (B.op h) m a B.unit b B.unit = 0) :
    iteratedDeriv k (fun t => B.covariance (B.weight h t) a b) 0 =
      minors (B.op h) k a B.unit b B.unit := by
  apply B.first_normalized h (B.covariance_smooth h a b)
    (d := fun m => minors (B.op h) m a B.unit b B.unit) _ k hz
  intro m
  simp_rw [numerator]
  exact B.minors_correct h _ _ _ _ _

def connected (r q : I → ℝ) (k : ℕ) :=
  ∑ a, ∑ b, r a * q b * minors (B.op h) k a B.unit b B.unit

theorem connected_correct (r q : I → ℝ) (k : ℕ) :
    iteratedDeriv k (fun t => B.bilinear (B.weight h t) r q * B.normSq h t) 0 =
      B.connected h r q k := by
  let u := fun a b t => r a * q b * B.minorQ h a B.unit b B.unit t
  have sm (a b) : Smooth (u a b) := contDiff_const.mul (B.minor_smooth h _ _ _ _)
  have eq : (fun t => B.bilinear (B.weight h t) r q * B.normSq h t) =
      fun t => ∑ a, ∑ b, u a b t := by
    funext t
    simp only [bilinear, Finset.sum_mul, u, mul_assoc, numerator]
  rw [eq, jet_total (u := fun a t => ∑ b, u a b t)
    (fun a _ => ContDiff.sum (fun b _ => sm a b))]
  apply Finset.sum_congr rfl
  intro a _
  rw [jet_total (u := u a) (fun b _ => sm a b)]
  apply Finset.sum_congr rfl
  intro b _
  unfold u
  rw [jet_scale _ (B.minor_smooth h _ _ _ _), minors_correct]

theorem bilinear_lead (r q : I → ℝ) (k : ℕ) (hz : ∀ m < k, B.connected h r q m = 0) :
    iteratedDeriv k (fun t => B.bilinear (B.weight h t) r q) 0 = B.connected h r q k := by
  apply B.first_normalized h _ (B.connected_correct h r q) k hz
  unfold bilinear
  exact ContDiff.sum (fun a _ => ContDiff.sum (fun b _ =>
    contDiff_const.mul (B.covariance_smooth h a b)))

theorem mixed_lead {D K Y P : Type} [Fintype D] [DecidableEq K] [Fintype Y] [DecidableEq P]
    (data : Orbital D K) (state : Orbital Y P) (U : X → D → ℝ)
    (S : X → D → Y) (γ : P) (i j : K) (k : ℕ)
    (hz : ∀ m < k, B.connected h (B.T data state S γ i) (B.G data U j) m = 0) :
    iteratedDeriv k (fun t => deriv (fun x => avg
      (tilt (B.weight h t) (data.readout U j) x) (data.hidden state S γ i)) 0) 0 =
      B.connected h (B.T data state S γ i) (B.G data U j) k := by
  simp_rw [fun t => (B.susceptibility data state _ (B.Z_pos h t).ne' U S γ i j).deriv, entry]
  exact B.bilinear_lead h _ _ k hz

end MBL.Orbital
