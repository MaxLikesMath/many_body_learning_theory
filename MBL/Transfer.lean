import MBL.Leading
import MBL.Coupling

/-! Exact first surviving susceptibility coefficient, allowing cancellations
within and between pairs of rows of the interpreter. -/
noncomputable section
namespace MBL
open scoped ContDiff
variable {n : ℕ} (E : Finset (Cube n)) (J r q : Cube n → ℝ)

def transferWalks (k : ℕ) :=
  ∑ a, ∑ b, r a * q b * connected E J k a b

theorem transfer_correct (k : ℕ) :
    iteratedDeriv k (fun t => contract (gibbs E J t) r q * pairRaw E J 0 0 t) 0 =
    transferWalks E J r q k := by
  let u := fun a b t => r a * q b * (C (gibbs E J t) a b * pairRaw E J 0 0 t)
  have sm (a b) : Smooth (u a b) :=
    contDiff_const.mul ((covariance_smooth E J a b).mul (pair_smooth E J 0 0))
  have eq : (fun t => contract (gibbs E J t) r q * pairRaw E J 0 0 t) =
      fun t => ∑ a, ∑ b, u a b t := by
    funext t
    simp only [contract, Finset.sum_mul, u, mul_assoc]
  rw [eq, jet_total (u := fun a t => ∑ b, u a b t)
    (fun a _ => ContDiff.sum (fun b _ => sm a b))]
  apply Finset.sum_congr rfl
  intro a _
  rw [jet_total (u := u a) (fun b _ => sm a b)]
  apply Finset.sum_congr rfl
  intro b _
  unfold u
  rw [jet_scale _ ((covariance_smooth E J a b).mul (pair_smooth E J 0 0)), connected_correct]

theorem transfer_lead (k : ℕ) (h : ∀ i < k, transferWalks E J r q i = 0) :
    iteratedDeriv k (fun t => contract (gibbs E J t) r q) 0 =
      transferWalks E J r q k / (Fintype.card (Cube n) : ℝ)^2 := by
  have sm : Smooth (fun t => contract (gibbs E J t) r q) := by
    unfold contract
    exact ContDiff.sum (fun a _ => ContDiff.sum (fun b _ =>
      contDiff_const.mul (covariance_smooth E J a b)))
  induction k using Nat.strong_induction_on with
  | h k ih =>
    have hz : ∀ i < k, iteratedDeriv i (fun t => contract (gibbs E J t) r q) 0 = 0 := by
      intro i hi
      rw [ih i hi (fun j hj => h j (lt_trans hj hi)), h i hi, zero_div]
    have hp : pairRaw E J 0 0 0 = (Fintype.card (Cube n) : ℝ)^2 := by
      simpa [walks] using walks_correct E J 0 0 0
    rw [eq_div_iff (by positivity), ← transfer_correct, jet_lead sm (pair_smooth E J 0 0) hz, hp]

theorem mixed_lead {s d : ℕ} (S : Cube n → Cube d → Cube s) (γ : Cube s)
    (i j : Cube d) (U : Cube n → Cube d → ℝ) (k : ℕ)
    (h : ∀ l < k, transferWalks E J (T S γ i) (G U j) l = 0) :
    iteratedDeriv k (fun t =>
      deriv (fun x => avg (tilt (gibbs E J t) (output U j) x) (stateMode S γ i)) 0) 0 =
      transferWalks E J (T S γ i) (G U j) k / (Fintype.card (Cube n) : ℝ)^2 := by
  simp_rw [fun t => (susceptibility _ (mass_pos E J t).ne' S γ i j U).deriv]
  exact transfer_lead E J _ _ k h
end MBL
